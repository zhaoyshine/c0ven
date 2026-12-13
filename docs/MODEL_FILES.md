# Model files

The default file is ISTA-DASLab's GSQ-RCO IQ3_S GGUF of Qwen3.8-Flash-Next
([ADR-0018](adr/0018-one-file-iq3s.md)). The engine also accepts [other Flash-Next quants](#the-other-quants)
and [Qwen4-35B-A3B](#qwen4-35b-a3b). The files for the default model are:

| Part | Files | Size | Needed for |
| --- | --- | ---: | --- |
| The model | the IQ3_S GGUF, 2 shards | 83.6 GB | everything |
| The DFlash 2 drafter | incoai's `model.safetensors` and `config.json`, in `dflash/` | 1.2 GB | drafting; the engine prefers it to the MTP layer |
| The draft (MTP) layer | 31 tensors from Qwen's BF16 checkpoint, in `mtp/` | 5.2 GB | drafting without `dflash/`; with neither, the engine decodes one token a step |
| The image encoder | `mmproj-Qwen3.8-Flash-Next-BF16.gguf` | 0.9 GB | images and video in requests |

At load the engine reads the model's sizes and trained context from the file
([ADR-0062](adr/0062-a-models-shape-comes-from-its-file.md)).
It stops, naming each problem, if a size that is still fixed at build time differs, if the sizes do not fit together, or
if they do not divide equally between the cards. The kernels are built for 512 and 256 experts a layer, so a file of
another count stops the same way ([ADR-0063](adr/0063-a-kernel-module-for-each-expert-count.md)).

## The model directory

Put every file in one directory:

```
<model dir>/
  Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf
  Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf
  mmproj-Qwen3.8-Flash-Next-BF16.gguf
  dflash/
    model.safetensors
    config.json
  mtp/
    mtp-manifest.json
    mtp.fc_embedding.weight
    ... (one file per tensor, 31 in all)
```

Keep the shards' names: the engine finds each shard from the others by the `-0000N-of-0000M` suffix. Keep the
directory on a filesystem that allows `O_DIRECT` reads, such as ext4 or xfs. The engine reads the weights and the
n-gram table that way, and a filesystem that refuses them stops it ([ADR-0015](adr/0015-ngram-table-on-the-ssd.md),
[ADR-0032](adr/0032-sleep-the-front-end-stays-the-engine-keeps-the-arena.md)). The engine only reads the directory, so
it can be mounted read-only.

## Pointing the engine at the files

`--model` takes the path of any shard. From that path the engine finds the rest:

| Part | Where the engine looks | To change it |
| --- | --- | --- |
| The other shards | beside it, by name | - |
| The drafter | `dflash/` beside the model when it holds `model.safetensors` and `config.json`, else the model GGUF's embedded MTP block (`nextn_predict_layers` with `blk.<layers>.nextn.*`), else `mtp/` when it holds `mtp-manifest.json`; a `dflash/` with only `dflash-manifest.json` is refused | `--engine-arg=--draft-dir=<dir-or-model-gguf>`; `--engine-arg=--no-draft` decodes without it |
| The image encoder | the one `mmproj-*.gguf` beside the model; with two or more, none | `--engine-arg=--vision=<file>`; `--engine-arg=--no-vision` reads no images |
| The tokenizer and chat template | the GGUF's metadata | `--tokenizer <tokenizer.json>`, `--chat-template <chat_template.jinja>` |

Without `--tokenizer`, the front end builds the tokenizer from the GGUF's vocabulary, merges and token types, with
the pre-tokenizer that `tokenizer.ggml.pre` names. `qwen35` (Flash-Next) uses NFC normalization. `qwen4` uses the
same splits without normalization and takes a whole piece when it is in the vocabulary. `joyai-llm` uses DeepSeek-V3's
splits without normalization. For other values or a missing key, give the model's `tokenizer.json`.

A missing drafter or encoder is not an error: the engine runs without it. The core takes a directory that holds
`model.safetensors` and `config.json` as DFlash 2's and any other as the MTP layer's. It refuses a directory that
holds `dflash-manifest.json` without them (so does the server's choice of `dflash/` beside the model, which does not fall back to `mtp/`), the older layout of DFlash 2 split into one file a tensor
([ADR-0067](adr/0067-dflash-2-loads-from-its-published-files.md)).

Use drafter weights trained for the target and its token IDs. The loaders check the tensor layout and card split;
they do not identify the target checkpoint or compare tokenizers.

At each load the engine quantises the draft layer's experts from BF16, which takes tens of seconds. Set
`ENGINE_CACHE_DIR` to a writable directory to keep the result between loads. The cache is keyed by the bytes of
`mtp-manifest.json`, the expert type and the card split, and a file that does not match is written again
([DEVELOPING.md](DEVELOPING.md)).

With Docker, mount the model directory at `/models` and give a volume for the cache, as in
the [quick start](../README.md#quick-start):

```bash
docker run ... -v <model dir>:/models:ro -v c0ven-cache:/cache -e ENGINE_CACHE_DIR=/cache \
  ghcr.io/avra-m3/c0ven/serve:main --model /models/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf ...
```

The tests find the same directory through `FLASH_MODEL_DIR`, by default `/models`, and skip when it is missing
([TESTING.md](TESTING.md)).

## Getting the files

`python -m tools.model_fetch` downloads a model file, the image encoder and the DFlash 2 drafter for you
([quick start](../README.md#3-download-it)). The sections below say what it fetches, and how to do it by hand.

### The model

[`ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF`](https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF)
at revision `ed59f92082b1e93c0e96d60a8b11aab089b52f09`, the revision Strata's `setup.py` pins. At that revision the
shards are in `IQ3_S/`:

```bash
base=https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/ed59f92082b1e93c0e96d60a8b11aab089b52f09/IQ3_S
wget -c "$base/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf" "$base/Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf"
sha256sum Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-0000*-of-00002.gguf
```

| Shard | Bytes | sha256 (= the Hub's LFS oid) |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00001-of-00002.gguf` | 54,817,524,224 | `4c1eb2ceb4915e1192f4f386021897bde56a97f40a0bb78bb86465e0f7d2aca3` |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_S-00002-of-00002.gguf` | 28,800,138,432 | `316b46f3a2dbd68c900f43136ab9449f9dcc3725dfd8c794847c204bc161e113` |

The Hub gives the same values at `GET /api/models/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/tree/<revision>/IQ3_S`
(`lfs.oid`, `lfs.size`). Together the shards are 83,617,662,656 B (83.6 GB).

#### The other quants

The same repository's `IQ3_XXS/`, `IQ2_XS/` and `Q2_0/` folders load too, at the same revision
([ADR-0038](adr/0038-the-other-quants-load.md), draft). Their second shard, the n-gram table, is byte for byte IQ3_S's
(the sha256 above), so a link to it under the quant's name serves. Put the image encoder's file and `mtp/` beside them
as for IQ3_S; without the encoder's file the engine leaves room for more experts and its speed is not comparable.
Their speed and agreement with IQ3_S are in [measurements/MEASUREMENTS.md](measurements/MEASUREMENTS.md#other-quants).

| First shard | Bytes | sha256 |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ3_XXS-00001-of-00002.gguf` | 47,039,860,096 | `219ea929900dfa9ef091f3aa473fdba6874b65fcb36526d7d851ac9e95856d15` |
| `Qwen3.8-Flash-Next-GSQ-RCO-IQ2_XS-00001-of-00002.gguf` | 39,225,954,592 | `92cee27ae5bbadcd732416a0f7a7f0acc092399dbbe8f5a5efa707c2ec0a49d7` |
| `Qwen3.8-Flash-Next-GSQ-RCO-Q2_0-00001-of-00002.gguf` | 37,623,740,192 | `69820c02ec7d0b45ef2ebb19d6620299db749fe2aded7f39f93c6b88b199b720` |

#### Unsloth's UD-IQ4_XS

[`unsloth/Qwen3.8-Flash-Next-GGUF`](https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF) at revision
`766911a6b7369840a91dbcd95f9f997acaab6cd6`, the three shards in `UD-IQ4_XS/`. It is 10.1 GB larger than IQ3_S and
closer to the BF16 checkpoint ([CHOOSING_A_MODEL.md](CHOOSING_A_MODEL.md)). The engine's tests, references and the
README's figures stay on IQ3_S. No other file from that repository has been loaded
([below](#unsloths-other-files)). Put the
image encoder's file, `dflash/` and `mtp/` beside it as for IQ3_S; Unsloth's own MTP files are not read.

```bash
base=https://huggingface.co/unsloth/Qwen3.8-Flash-Next-GGUF/resolve/766911a6b7369840a91dbcd95f9f997acaab6cd6/UD-IQ4_XS
wget -c "$base/Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf" "$base/Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf" "$base/Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf"
sha256sum Qwen3.8-Flash-Next-UD-IQ4_XS-0000*-of-00003.gguf
```

| Shard | Bytes | sha256 (= the Hub's LFS oid) |
| --- | ---: | --- |
| `Qwen3.8-Flash-Next-UD-IQ4_XS-00001-of-00003.gguf` | 10,946,624 | `5ce89370720f8bf90890f439361282104c1aa1482d4013bb9a50923e758e71a4` |
| `Qwen3.8-Flash-Next-UD-IQ4_XS-00002-of-00003.gguf` | 49,835,229,856 | `577a38a2392b40ca2193cea502e1d92f60b8cd370675d308e0ec21885d9daaa7` |
| `Qwen3.8-Flash-Next-UD-IQ4_XS-00003-of-00003.gguf` | 43,836,407,744 | `d4634e6d84f0ebb0940be15c90d3790bf6464e3dea3a1cddc567dc0e83ad8833` |

Together the shards are 93,682,584,224 B (93.7 GB). Every tensor and its type is in
[tensors-UD-IQ4_XS.tsv](model/tensors-UD-IQ4_XS.tsv).

#### Unsloth's other files

The engine has kernels for every type in the repository's other folders at the same revision, but none of the files
has been loaded. The kernel tests check the kernels for the expert types only these files use (IQ1_S and Q5_1, and
Q4_K, Q5_K, Q6_K and Q8_0 for gate and up) on random blocks, not on a file's weights
([DEVELOPING.md](DEVELOPING.md#tests)). The experts' types, read from the files' headers, with the number of layers
(gate and up have the same type in each layer):

| Folder | Gate and up | Down |
| --- | --- | --- |
| `UD-IQ1_S/` | IQ1_S 34, IQ2_XXS 14 | IQ4_NL |
| `UD-IQ1_M/` | IQ1_M 24, IQ2_XXS 24 | IQ4_NL |
| `UD-Q2_K_XL/` | IQ2_XS 47, IQ3_XXS 1 | IQ4_NL |
| `UD-IQ3_XXS/` | IQ2_S 47, IQ3_S 1 | IQ4_NL |
| `UD-Q3_K_XL/` | IQ3_XXS 47, IQ4_XS 1 | IQ4_NL 43, Q8_0 5 |
| `UD-Q4_K_XL/` | Q4_K 47, Q5_K 1 | Q5_1 43, Q8_0 5 |
| `UD-Q5_K_XL/` | Q5_K 47, Q6_K 1 | Q8_0 |
| `UD-Q6_K_XL/` | Q6_K 47, Q8_0 1 | Q8_0 |
| `Q8_0/` | Q8_0 | Q8_0 |

Their other tensors are Q4_K, Q5_K, Q6_K, Q8_0, IQ4_NL, BF16 and F32, which the engine reads. `Q8_0/` also stores
`ssm_alpha`, `ssm_beta` and the hyper-connections' inject weights as Q8_0, where the other files have F32; the engine
holds those weights as BF16 and converts them from either type.

### Qwen4-35B-A3B

Give `--model` the Qwen4 GGUF or one of its shards. For example, put both
[UD-Q4_K_XL shards](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/tree/85a51187d937d87d799be9a10fa30732ee31432c/UD-Q4_K_XL)
in one directory and use `--model /models/Qwen4-35B-A3B-UD-Q4_K_XL-00001-of-00002.gguf`.
The [tensor table](model/tensors-Qwen4-35B-A3B-UD-Q4_K_XL.tsv) lists the decoder's weights.
The model is Qwen4; its GGUF uses the architecture key `qwen4exp`
([ADR-0086](adr/0086-isolate-the-qwen4-model.md)).

For images, place the matching [BF16 projector](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF/blob/85a51187d937d87d799be9a10fa30732ee31432c/mmproj-BF16.gguf)
beside the model. For drafting, put `config.json` and `model.safetensors` from
[RadixArk's Qwen4 DFlash 2](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/tree/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7) in `dflash/`.
Its [target IDs](https://huggingface.co/RadixArk/Qwen4-35B-A3B-Dflash2/blob/cb9d9b21871526620506c9a6fb4d3f5ffff1bdc7/config.json#L53-L61)
select the [following layer](https://github.com/sgl-project/sglang/blob/b69214f35e86050e9e7663fefb0836c2b630b323/python/sglang/srt/models/qwen3_vl.py#L1666-L1674)'s
[mixed attention input](https://github.com/sgl-project/sglang/blob/b69214f35e86050e9e7663fefb0836c2b630b323/python/sglang/srt/models/qwen4_exp.py#L1968-L1984).
The Qwen4 DFlash drafter stores its sliding keys and values in FP16 and accumulates attention in FP32.
For raw MTP, [fetch the Qwen4 head](#the-mtp-layer) when the GGUF omits the embedded NextN block. Its router has 256
experts and a 2,048-value embedding; the Flash-Next head cannot be used. When the GGUF embeds a NextN block
(`blk.40.nextn.*`), the engine loads it directly without a separate `mtp/` directory (standalone MTP GGUFs are not
read). Without embedded or separate draft weights it uses the decoder alone.

#### A smaller DFlash output vocabulary

With `draft-vocab.u32` in the Qwen4 DFlash directory, the drafter scores only the listed target
token IDs. The target still verifies against its full vocabulary. Without the file the drafter scores
the full vocabulary too. The file contains 1 to 65,536 strictly increasing unsigned 32-bit IDs in
little-endian order, with no header. A truncated file, a duplicate or an out-of-range ID fails the load.

Calibrate on representative **completions**. Use a separate corpus for each workload you serve, such as code,
prose and structured extraction. Include the formats and languages you expect the target to generate. Keep the
requests and completions used to measure acceptance out of calibration.

```bash
uv run python -m tools.dflash_vocab --tokenizer /path/to/tokenizer.json --coverage 0.999 \
  --output /path/to/staging/draft-vocab.u32 /path/to/code /path/to/prose /path/to/extraction
```

Use the tokenizer whose IDs match the served target GGUF. Each corpus is a UTF-8 document or a directory
of `.txt` documents, searched recursively. The tool tokenizes each file whole, preserving line breaks and
without adding special tokens. It reserves the tokenizer's special IDs, whitespace-only tokens and tokens
containing control characters, including newline and tab. For each corpus it adds the most frequent remaining
IDs until the selected IDs cover the requested fraction of token occurrences. Ties go to the smaller ID.
By default it then fills remaining map slots up to `--max-ids` (`65,536`) using the highest per-corpus relative
frequency across observed corpus tokens; pass `--no-fill` to stop at the coverage target. It writes the union in ID
order and reports its size and coverage for each corpus. If the coverage target exceeds `--max-ids`, the command fails.

When `draft-vocab.u32` is present, the Qwen4 DFlash drafter keeps the default `0.5` draft probability floor
(overridable via `draft_min_p` if a smaller map needs a tighter floor). Check held-out completion coverage using the
target's emitted token IDs: count the occurrences found in the map and divide by all completion token occurrences.
Missing IDs cannot be drafted. Coverage alone does not predict acceptance or speed. Compare both on held-out requests
with and without the map before placing it beside the DFlash weights.

### The image encoder

The same repository at revision `1c04b8102ca5346f1faf4d9914503e378d713021`
([ADR-0031](adr/0031-images-through-the-prompt-path.md)), at its top level:

```bash
wget -c https://huggingface.co/ISTA-DASLab/Qwen3.8-Flash-Next-GSQ-RCO-GGUF/resolve/1c04b8102ca5346f1faf4d9914503e378d713021/mmproj-Qwen3.8-Flash-Next-BF16.gguf
```

It is 907,543,008 B, with sha256 `b1a82259702816a5330d7bd7607cd9676b11780e79ff7348c21103ff3ce49bd0`. What it holds
is in [spec/MODEL_VISION.md](spec/MODEL_VISION.md).

### The MTP layer

When the model GGUF embeds a NextN prediction block (`nextn_predict_layers` and `blk.<layers>.nextn.*`), the engine
reads the MTP layer directly from the GGUF and prefers it to a separate `mtp/` directory (while still preferring
`dflash/` when present). Quantised MTP experts in the GGUF are packed directly without re-quantising; unquantised
BF16/F16/F32 experts are quantised to IQ4_NL at load.

Fetching the MTP tensors separately is a fallback for released GGUFs that leave the NextN block out: `tools.mtp_fetch`
takes it from the BF16 checkpoint.

Run the command for your model from the checkout, with the server stopped. Give `--dir` the `mtp/` directory
beside the GGUF. If `dflash/` is present, [select the MTP directory explicitly](#pointing-the-engine-at-the-files).

| Target | BF16 checkpoint revision | Tensor ranges and SHA256 |
| --- | --- | --- |
| Qwen4-35B-A3B | [`849378c8db0d4537b7c6731738147378729d8920`](https://huggingface.co/Qwen/Qwen4-35B-A3B/tree/849378c8db0d4537b7c6731738147378729d8920) | [Qwen4 manifest](model/mtp-Qwen4-35B-A3B.json) |
| Qwen3.8-Flash-Next | [`de4b8e4d43b917e7706784d8bb445c9af86a3540`](https://huggingface.co/Qwen/Qwen3.8-Flash-Next/tree/de4b8e4d43b917e7706784d8bb445c9af86a3540) | [Flash-Next manifest](model/mtp-manifest.json) |

```bash
python -m tools.mtp_fetch qwen4 --dir /models/qwen4/mtp
# Or, for the Flash-Next model directory:
python -m tools.mtp_fetch flash-next --dir /models/mtp
```

The tool fetches only the missing tensor ranges. It checks the byte count and SHA256 of every tensor, including
files already present, and refuses to replace a tensor with the wrong bytes. Run the same command after an
interruption; completed tensors stay in place. Once every tensor matches, the tool installs the pinned manifest
as `mtp-manifest.json`. This also repairs a nested manifest without downloading weights that already match.

Each file is named after its tensor and holds raw little-endian BF16 values, without a header. The manifest is a
flat JSON object: each key is a tensor name and its value holds `dtype` (`"BF16"`), `shape` (dimensions in
safetensors order), `shard`, `file_range` (absolute start and exclusive end in bytes), `bytes` and `sha256`.
There is no enclosing `tensors` key.

The loader checks the byte length of each raw tensor it uses, including the experts when their cache is present.
If the directory has a manifest, its BF16 shapes must match the raw layout. The router can have 256 or 512 expert
rows independently of the target's router. The head borrows the target's residual streams, embedding, output head and
decode scratch. Its attention dimensions, hyper-connection rank and expert width must fit that layout. Each card
takes equal shares of the attention heads and expert width, with a multiple of 64 expert values per card.

### The DFlash 2 drafter

DFlash 2 is a separate small model trained to draft for Qwen3.8-Flash-Next: five dense layers that read the main
model's hidden states and propose up to 7 tokens in one pass. It comes from
[`incoai/Qwen3.8-Flash-Next-DFlash2`](https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2) at revision
`a22a1744e85c17364dcc54a6a420af7135d4c7f6`. Put two of its files in `dflash/` as they are:

| File | Size | sha256 |
| --- | ---: | --- |
| `model.safetensors` | 1,206,140,008 B | `d6723f2a359eaf33ec0c95f22ae8edda896774020c552296a85e1913b4d3186f` |
| `config.json` | 1,236 B | `2409575986f9ea24d455343eb469c0e6940def5edab1d1be503bb8eb4cc3b1b9` |

`tools.model_fetch` downloads both, `config.json` last. By hand:

```bash
mkdir -p <model dir>/dflash && cd <model dir>/dflash
for f in model.safetensors config.json; do
  curl -fLO https://huggingface.co/incoai/Qwen3.8-Flash-Next-DFlash2/resolve/a22a1744e85c17364dcc54a6a420af7135d4c7f6/$f
done
sha256sum model.safetensors config.json
```

The core reads each tensor's byte range from the file's header and does not load the tensors whose names start with
`candidate_selector.`: the engine does not use the checkpoint's candidate selector.

The engine takes the mask token (248,077) and the main model's layers it reads (5, 15, 25, 35 and 45) from
`config.json`. Its kernels are built for the drafter's sizes (`core/models/qwen4exp/layout.h`): hidden size
2,560, 32 query and 8 KV heads of 128, MLP 7,680, RMS norms with eps 1e-6 and no +1, RoPE base 10,000, a window of
2,048, a block of 8 rows. The load checks each against `config.json` and stops when one differs.
