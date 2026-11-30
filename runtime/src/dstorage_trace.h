#pragma once
#include <windows.h>

namespace vexport::dstorage {
inline bool trace_enabled() {
    static const bool enabled = [] {
        char value[2]{};
        return GetEnvironmentVariableA("VEXPORT_DSTORAGE_TRACE", value, sizeof value) == 1 && value[0] == '1';
    }();
    return enabled;
}
} // namespace vexport::dstorage
