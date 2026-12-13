// Modified for irodori-ane. See NOTICE.
#pragma once

#include <filesystem>
#include <string>

namespace irodori {
std::string sha256_of(const std::filesystem::path & path);
}
