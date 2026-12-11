// open_model (api/model.h): the one place that names each architecture the core runs (ADR-0061).
#include <memory>
#include <stdexcept>
#include <string>

#include "api/model.h"
#include "load/gguf.h"
#include "models/open.h"
#include "models/qwen4/factory.h"
#include "models/qwen4exp/model.h"

namespace engine {

std::string model_key(const std::string &path) {
  const auto id = gguf_identity(path, "qwen4exp");
  if (id.architecture != "qwen4exp")
    throw std::runtime_error(path + ": the engine does not run architecture " + id.architecture);
  return id.embedding_length && qwen4::matches_embedding(*id.embedding_length) ? "qwen4" : "qwen4exp";
}

std::unique_ptr<Model> open_model(const std::string &path, const Options &opt) {
  if (model_key(path) == "qwen4") return qwen4::open(path, opt);
  return std::make_unique<qwen4exp::Model>(path, opt);
}

}  // namespace engine
