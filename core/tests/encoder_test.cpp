// Level 4 (docs/TESTING.md): the image encoder against reference rows for the same
// images and video frame pairs. Gate, per image: the rows' mean cosine similarity at least 0.999 and the least at
// least 0.95; no largest-error gate (docs/measurements/MEASUREMENTS.md#2026-10-17-encoder-reference says why).
// encoder_test [reference dir] [cards, default 2] [projector GGUF]. See docs/DEVELOPING.md for the defaults.
// FLASH_ENCODER_OUT=<dir> writes the engine's rows there.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>

#ifdef TEST_QWEN4
#include "models/qwen4/model.h"
namespace tested = engine::qwen4;
#else
#include "models/qwen4exp/model.h"
namespace tested = engine::qwen4exp;
#endif
#include "test_util.h"

using namespace engine;

namespace {

std::vector<char> slurp(const std::string &path) {
  std::ifstream f(path, std::ios::binary);
  return std::vector<char>(std::istreambuf_iterator<char>(f), {});
}

}  // namespace

int main(int argc, char **argv) {
  if (test::gpus() == 0) return test::no_gpu();
#ifdef TEST_QWEN4
  const char *file = std::getenv("QWEN4_35B_GGUF");
  if (!file) return test::skip("set QWEN4_35B_GGUF");
  const std::string path = file;
  const std::string dir = argc > 1 ? argv[1] : "reference/qwen4/vision";
  const std::string vision =
      argc > 3 ? argv[3] : (std::filesystem::path(file).parent_path() / "mmproj-BF16.gguf").string();
#else
  const std::string path = test::model_path();
  if (path.empty()) return test::skip("model not found under FLASH_MODEL_DIR");
  const char *rd = std::getenv("FLASH_REF_DIR");
  const std::string dir = argc > 1 ? argv[1] : std::string(rd ? rd : "/scratch/probes") + "/vision";
  const char *md = std::getenv("FLASH_MODEL_DIR");
  const std::string vision =
      argc > 3 ? argv[3] : std::string(md ? md : "/models") + "/mmproj-Qwen3.8-Flash-Next-BF16.gguf";
#endif
  if (!std::ifstream(vision)) return test::skip("no " + vision);
  std::vector<std::string> names;
  for (const char *n : {"img8", "img64", "img252", "img4096", "vid64", "vid252"})
    if (std::ifstream(dir + "/" + n + ".emb")) names.push_back(n);
  if (names.empty()) return test::skip("no reference embeddings in " + dir);

  Options opt;
  opt.hugetlb_arena = true;
  opt.max_cards = argc > 2 ? (uint32_t)std::stoul(argv[2]) : 2;
  opt.max_ctx = 8192;
  opt.vision_path = vision;
  const uint32_t width = (uint32_t)GgufModel(path).get_int("qwen4exp.embedding_length");
  tested::Model model(path, opt);
  std::printf("loaded on %u card(s); images up to %u tokens\n", model.info().cards, model.image_tokens_max());
  int compared = 0, failures = 0;
  for (const std::string &name : names) {
    // .grid: height and width in patches, then the frames (absent: 1); .u8: patches in the encoder's order; .emb:
    // MTMD_DEBUG_EMBEDDINGS' format.
    uint32_t gh = 0, gw = 0, frames = 1;
    {
      std::ifstream g(dir + "/" + name + ".grid");
      g >> gh >> gw;
      if (uint32_t f; g >> f) frames = f;
    }
    const std::vector<char> pix = slurp(dir + "/" + name + ".u8"), emb = slurp(dir + "/" + name + ".emb");
    const uint32_t tokens = gh / 2 * (gw / 2);
    EXPECT(pix.size() == (size_t)gh * gw * 768 * frames, "%s: %zu bytes of pixels", name.c_str(), pix.size());
    int32_t hdr[2];
    EXPECT(emb.size() >= sizeof hdr, "%s: no reference header", name.c_str());
    std::memcpy(hdr, emb.data(), sizeof hdr);
    EXPECT((uint32_t)hdr[0] == tokens && (uint32_t)hdr[1] == width, "%s: the reference has %d x %d",
           name.c_str(), hdr[0], hdr[1]);
    const size_t values = (size_t)tokens * width;
    EXPECT(emb.size() == sizeof hdr + values * sizeof(float), "%s: reference has %zu bytes", name.c_str(), emb.size());
    if (tokens > model.image_tokens_max()) {
      std::printf("%-8s %u tokens: over the limit, skipped\n", name.c_str(), tokens);
      continue;
    }
    std::vector<float> ref(values);
    std::memcpy(ref.data(), emb.data() + sizeof hdr, values * sizeof(float));
    Image im;
    im.grid_h = gh;
    im.grid_w = gw;
    im.frames = frames;
    im.pixels = reinterpret_cast<const uint8_t *>(pix.data());
    std::vector<float> out(values);
    for (int run = 0; run < 2; run++) {
      const auto t0 = std::chrono::steady_clock::now();
      model.encode_image(im, out.data());
      const double ms = std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
      if (run == 1) std::printf("%-8s %u tokens: %.1f ms (second run)\n", name.c_str(), tokens, ms);
    }
    if (const char *od = std::getenv("FLASH_ENCODER_OUT")) {  // <dir>/<name>.emb, the reference's format
      std::ofstream f(std::string(od) + "/" + name + ".emb", std::ios::binary);
      const int32_t h[2] = {(int32_t)tokens, (int32_t)width};
      f.write(reinterpret_cast<const char *>(h), 8);
      f.write(reinterpret_cast<const char *>(out.data()), (std::streamsize)(out.size() * 4));
    }
    double maxerr = 0, maxref = 0, mincos = 1, sumcos = 0;
    for (uint32_t t = 0; t < tokens; t++) {
      double dot = 0, na = 0, nb = 0;
      for (uint32_t i = 0; i < width; i++) {
        const double r = ref[(size_t)t * width + i], g = out[(size_t)t * width + i];
        maxref = std::max(maxref, std::fabs(r));
        const double e = std::fabs(r - g);
        maxerr = std::isnan(e) ? INFINITY : std::max(maxerr, e);
        dot += r * g;
        na += r * r;
        nb += g * g;
      }
      const double cs = dot / std::sqrt(na * nb);
      mincos = std::isnan(cs) ? -1 : std::min(mincos, cs);
      sumcos += cs;
    }
    const double rel = maxerr / maxref, meancos = sumcos / tokens;
    const bool ok = meancos >= 0.999 && mincos >= 0.95;
    compared++;
    failures += !ok;
    std::printf("%-8s cosine mean %.6f, least %.6f; max error %.2e of %.3g %s\n", name.c_str(), meancos, mincos, rel,
                maxref, ok ? "ok" : "FAIL");
  }
  if (compared == 0) return test::skip("all reference images exceed the encoder's token limit");
  EXPECT(failures == 0, "%d image(s) over tolerance", failures);
  std::printf("PASS\n");
  return 0;
}
