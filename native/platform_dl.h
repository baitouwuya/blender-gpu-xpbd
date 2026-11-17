// SPDX-License-Identifier: GPL-2.0-or-later
// Cross-Platform Dynamic Library Loader & C ABI Export Macros (Windows / macOS / Linux)

#pragma once

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#define GPUXPBD_API extern "C" __declspec(dllexport)
#define VKAPI_CALL __stdcall
#define VKAPI_PTR __stdcall
#else
#include <dlfcn.h>
#define GPUXPBD_API extern "C" __attribute__((visibility("default")))
#define VKAPI_CALL
#define VKAPI_PTR
#endif

#include <initializer_list>
#include <string>

struct DynLib {
#if defined(_WIN32)
    HMODULE handle = nullptr;
#else
    void* handle = nullptr;
#endif

    bool is_open() const { return handle != nullptr; }

    bool open(const char* name) {
        if (handle) return true;
        if (!name || !name[0]) return false;
#if defined(_WIN32)
        handle = LoadLibraryA(name);
#else
        handle = dlopen(name, RTLD_NOW | RTLD_LOCAL);
#endif
        return handle != nullptr;
    }

    bool open_any(std::initializer_list<const char*> names) {
        if (handle) return true;
        for (const char* name : names) {
            if (open(name)) return true;
        }
        return false;
    }

    void* sym(const char* symbol) const {
        if (!handle || !symbol) return nullptr;
#if defined(_WIN32)
        return reinterpret_cast<void*>(GetProcAddress(handle, symbol));
#else
        return dlsym(handle, symbol);
#endif
    }
};

inline thread_local std::string g_last_error;
