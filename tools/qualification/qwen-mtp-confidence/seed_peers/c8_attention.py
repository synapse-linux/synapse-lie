# SPDX-License-Identifier: MIT
"""Screen the existing automatic F32 selector on a private Q4 C8 relink."""
import shlex
import shutil
from pathlib import Path
from tempfile import TemporaryDirectory

ENGINE = "9d36d7460f02954832b976d50a686a2e10775fbca233b46e409f5243943022dc"
EXECUTOR = "eaf8e998cc32c68c492e5ffba806acfa948e9f4e23fbb8dea796a28d2ce7eb7b"
ARCHIVE = "cd91796dda9569f9dcd8d62f4c58f23ca2d60743ab70f153c07c41fe5fe218e7"
ANCHOR = "        if (mtp_f32) {"
PROBE = r'''        // Qualification only. Keep all existing per-chunk guards.
        const char* probe = std::getenv("LIE_DIAG_C8_Q4_F32");
        if (!probe || (std::strcmp(probe, "1") && std::strcmp(probe, "0")) ||
            mtp_f32 || options.decode_concurrency != 8 || options.max_context != 16384 ||
            exec.max_batch != 2048 || !m->HasMtp() || (m->vision_ && *m->vision_) ||
            m->weights_->layers.size() != 48) std::abort();
        for (const auto& layer : m->weights_->layers) {
          if (layer.ffn_gate_exps.type != core::GgmlType::kQ4_K ||
              layer.ffn_up_exps.type != core::GgmlType::kQ4_K ||
              layer.ffn_down_exps.type != core::GgmlType::kMXFP4) std::abort();
        }
        if (probe[0] == '1')
          exec.lie_c1_mtp_f32_prefill = MtpF32Prefill::kAutomatic;
        std::fprintf(stderr, "G01_C8_F32 enabled=%d\n",
                     int(exec.lie_c1_mtp_f32_prefill == MtpF32Prefill::kAutomatic));
'''


def insert_probe(source):
    if source.count(ANCHOR) != 1 or "G01_C8_F32" in source:
        raise ValueError("unexpected engine input")
    return source.replace(ANCHOR, PROBE + ANCHOR)


def relink(tree, out, argv, run, sha):
    model = Path("src/models/qwen38_flash_next")
    provider = tree/"build/g01-unified-q4-seed-peers-prov-r1"
    cache = (provider/"CMakeCache.txt").read_text().splitlines()
    root, = [v.split("=", 1)[1] for v in cache if v.startswith("GUFO_SOURCE:UNINITIALIZED=")]
    src = Path(root)/model
    archive = provider/model/"libgufo_qwen38_flash_next.a"
    flags = provider/model/"CMakeFiles/gufo_qwen38_flash_next.dir/flags.make"
    args = [shlex.split(v.split("=", 1)[1]) for v in flags.read_text().splitlines()
            if v.startswith(("CXX_DEFINES =", "CXX_INCLUDES =", "CXX_FLAGS ="))]
    if (str(archive) not in argv or len(args) != 3 or sha(archive) != ARCHIVE or
            sha(src/"engine.cpp") != ENGINE or sha(src/"kernels/rocm/executor.cpp") != EXECUTOR):
        raise ValueError("provider does not match the retained Q4 build")
    obj = out/"engine.cpp.o"
    with TemporaryDirectory(dir=out) as tmp:
        engine = Path(tmp)/"engine.cpp"
        engine.write_text(insert_probe((src/"engine.cpp").read_text()))
        generated = sha(engine)
        run("engine", argv[0], *(a for group in args for a in group),
            "-iquote", src, "-c", engine, "-o", obj)
        # Retain archive extraction order so the device image stays identical.
        private = Path(tmp)/archive.name
        shutil.copyfile(archive, private)
        run("overlay", "ar", "rs", private, obj)
        argv[argv.index(str(archive))] = str(private)
        run("candidate-link", *argv)
    return dict(engine=ENGINE, executor=EXECUTOR, archive=ARCHIVE,
                generated=generated, flags=sha(flags), object=sha(obj))
