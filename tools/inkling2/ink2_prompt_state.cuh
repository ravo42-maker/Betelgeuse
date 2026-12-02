// Standalone prompt state for decode replay. Cache rows are stored in logical position order.
using PromptStatePart = std::pair<void*, size_t>;

std::vector<PromptStatePart> prompt_state_parts(int n) {
    sess_bind_arrays();
    std::vector<PromptStatePart> parts;
    auto append_rows = [&](const SessArr& a, int lo) {
        while (lo < n) {
            const int row = lo % a.cap;
            const int len = std::min(n - lo, a.cap - row);
            parts.push_back({a.d + (size_t) row * a.b, (size_t) len * a.b});
            lo += len;
        }
    };
    for (const auto& a : g_sess.full) append_rows(a, 0);
    for (const auto& a : g_sess.ring) append_rows(a, std::max(0, n - WINDOW));
    parts.insert(parts.end(), g_sess.conv.begin(), g_sess.conv.end());
    return parts;
}

bool prompt_state_header(std::vector<uint64_t>& header, int n, size_t device_bytes) {
    // Revise the magic when cache layout or prompt semantics change.
    const bool mixed_fmt = std::any_of(std::begin(g_latent.v), std::end(g_latent.v), [](const auto& visit) {
        return visit.rank && visit.fmt != g_latent.fmt;
    });
    header = {mixed_fmt ? 0x32545350324b4e49ULL : 0x31545350324b4e49ULL, (uint64_t) n, (uint64_t) E.ctx, (uint64_t) E.kvm,
              (uint64_t) PF.TP, (uint64_t) PF.tc, (uint64_t) g_latent.fmt,
              (uint64_t) NCALLS, (uint64_t) WINDOW, (uint64_t) HR, (uint64_t) VOCAB, device_bytes};
    for (const auto& visit : g_latent.v) header.push_back((uint64_t) visit.rank);
    if (mixed_fmt) for (const auto& visit : g_latent.v) header.push_back(visit.rank ? (uint64_t) visit.fmt : 0);
    const char* files[] = {E.ck->path.c_str(), g_latent.active ? std::getenv("INK2_KV_LATENT") : nullptr};
    for (const char* path : files) {
#ifdef _WIN32
        // No inode on Windows. Size and write time identify the file.
        struct _stat64 st {};
        if (path && _stat64(path, &st) != 0) return false;
        header.insert(header.end(), {(uint64_t) st.st_dev, (uint64_t) 0, (uint64_t) st.st_size, (uint64_t) st.st_mtime, (uint64_t) 0});
#else
        struct stat st {};
        if (path && stat(path, &st) != 0) return false;
        header.insert(header.end(), {(uint64_t) st.st_dev, (uint64_t) st.st_ino, (uint64_t) st.st_size,
                       (uint64_t) st.st_mtim.tv_sec, (uint64_t) st.st_mtim.tv_nsec});
#endif
    }
    return true;
}

bool prompt_state_io(const std::string& path, const std::vector<int>& ids, vec& logits, bool save) {
    const double start = now_ms();
    const auto parts = prompt_state_parts((int) ids.size());
    size_t device_bytes = 0;
    for (const auto& p : parts) device_bytes += p.second;
    std::vector<uint64_t> header;
    if (!prompt_state_header(header, (int) ids.size(), device_bytes)) {
        std::fprintf(stderr, "prompt state: cannot identify the model or latent projection\n");
        return false;
    }
    const size_t expected = header.size() * sizeof(uint64_t) + ids.size() * sizeof(int)
                            + logits.size() * sizeof(float) + device_bytes;
    std::string temp = path + ".partial.XXXXXX";
    FILE* fp = nullptr;
    if (save) {
#ifdef _WIN32
        if (_mktemp_s(temp.data(), temp.size() + 1) == 0) fp = std::fopen(temp.c_str(), "wbx");
#else
        const int fd = mkstemp(temp.data());
        if (fd >= 0) {
            fp = fdopen(fd, "wb");
            if (!fp) { close(fd); unlink(temp.c_str()); }
        }
#endif
    } else {
        fp = std::fopen(path.c_str(), "rb");
    }
    if (!fp) {
        std::fprintf(stderr, "prompt state: cannot open %s\n", path.c_str());
        return false;
    }
    auto transfer = [&](void* data, size_t bytes) {
        return save ? std::fwrite(data, 1, bytes, fp) == bytes : std::fread(data, 1, bytes, fp) == bytes;
    };
    bool ok;
    std::vector<int> file_ids(ids);
    if (save) {
        ok = transfer(header.data(), header.size() * sizeof(uint64_t));
    } else {
        std::vector<uint64_t> file_header(header.size());
#ifdef _WIN32
        struct _stat64 st {};
        ok = _fstat64(_fileno(fp), &st) == 0 && (st.st_mode & _S_IFREG) != 0 && (uint64_t) st.st_size == expected
#else
        struct stat st {};
        ok = fstat(fileno(fp), &st) == 0 && S_ISREG(st.st_mode) && st.st_size == (off_t) expected
#endif
             && transfer(file_header.data(), file_header.size() * sizeof(uint64_t)) && file_header == header;
    }
    ok = ok && transfer(file_ids.data(), ids.size() * sizeof(int)) && file_ids == ids
         && transfer(logits.data(), logits.size() * sizeof(float));
    if (ok) {
        std::vector<uint8_t> scratch(16 << 20);
        const auto direction = save ? cudaMemcpyDeviceToHost : cudaMemcpyHostToDevice;
        if (!save) kv_fit((int) ids.size());
        CK(cudaDeviceSynchronize());
        for (const auto& [ptr, size] : parts) {
            for (size_t offset = 0; ok && offset < size;) {
                const size_t bytes = std::min(scratch.size(), size - offset);
                auto* device = static_cast<uint8_t*>(ptr) + offset;
                if (save) CK(cudaMemcpy(scratch.data(), device, bytes, direction));
                ok = transfer(scratch.data(), bytes);
                if (ok && !save) CK(cudaMemcpy(device, scratch.data(), bytes, direction));
                offset += bytes;
            }
            if (!ok) break;
        }
    }
#ifdef _WIN32
    if (save && ok) ok = std::fflush(fp) == 0 && _commit(_fileno(fp)) == 0;
#else
    if (save && ok) ok = std::fflush(fp) == 0 && fsync(fileno(fp)) == 0;
#endif
    if (std::fclose(fp) != 0) ok = false;
    if (save) {
#ifdef _WIN32
        // A move without replace fails when the target exists, same as link().
        if (ok) ok = MoveFileExA(temp.c_str(), path.c_str(), 0) != 0;
        if (!ok) DeleteFileA(temp.c_str());
#else
        if (ok) ok = link(temp.c_str(), path.c_str()) == 0;
        unlink(temp.c_str());
#endif
    }
    if (!ok) {
        std::fprintf(stderr, "prompt state: %s failed (file exists, incomplete, incompatible, or I/O error): %s\n",
                     save ? "save" : "load", path.c_str());
        return false;
    }
    if (!save) {
        g_slide_last_pos = (int) ids.size() - 1;
        cisa_reindex((int) ids.size());
        CK(cudaStreamSynchronize(cudaStreamPerThread));
    }
    std::fprintf(stderr, "prompt state: %s %zu tokens, %zu MiB in %.3f s, logits %016llx\n",
                 save ? "saved" : "restored", ids.size(), expected >> 20, (now_ms() - start) / 1000, sess_hash(logits));
    return true;
}

// The optional profiler is loaded after prefill or restore. Production builds do not link CUPTI.
struct DecodeTrace {
    void* library = nullptr;
    void (*mark)(const char*, int) = nullptr;
    void (*stop)() = nullptr;

    bool begin(const char* path) {
        if (!path || !*path) return true;
#ifdef _WIN32
        library = LoadLibraryA(path);
        if (!library) {
            std::fprintf(stderr, "decode trace: cannot load %s\n", path);
            return false;
        }
        auto symbol = [&](const char* name) { return reinterpret_cast<void*>(GetProcAddress(static_cast<HMODULE>(library), name)); };
#else
        library = dlopen(path, RTLD_NOW | RTLD_LOCAL);
        if (!library) {
            std::fprintf(stderr, "decode trace: %s\n", dlerror());
            return false;
        }
        auto symbol = [&](const char* name) { return dlsym(library, name); };
#endif
        auto start = reinterpret_cast<int (*)()>(symbol("ink2_cupti_start"));
        mark = reinterpret_cast<void (*)(const char*, int)>(symbol("ink2_cupti_mark"));
        stop = reinterpret_cast<void (*)()>(symbol("ink2_cupti_stop"));
        if (start && mark && stop && start()) return true;
        std::fprintf(stderr, "decode trace: failed to start %s\n", path);
        return false;
    }
};
