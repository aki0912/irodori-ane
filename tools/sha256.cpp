// Modified for irodori-ane. See NOTICE.
#include "sha256.h"

#include <CommonCrypto/CommonDigest.h>
#include <fstream>
#include <stdexcept>
#include <vector>

namespace fs = std::filesystem;
namespace irodori {

std::string sha256_of(const fs::path & p) {
    std::ifstream in(p, std::ios::binary);
    if (!in) throw std::runtime_error("cannot open " + p.string());
    std::vector<char> buffer(1 << 20);
    CC_SHA256_CTX ctx;
    CC_SHA256_Init(&ctx);
    while (in.read(buffer.data(), buffer.size()) || in.gcount() > 0)
        CC_SHA256_Update(&ctx, buffer.data(), (CC_LONG) in.gcount());
    if (!in.eof()) throw std::runtime_error("cannot read " + p.string());
    unsigned char bytes[CC_SHA256_DIGEST_LENGTH];
    CC_SHA256_Final(bytes, &ctx);
    std::string result;
    const char * digits = "0123456789abcdef";
    for (unsigned char b : bytes) {
        result += digits[b >> 4];
        result += digits[b & 15];
    }
    return result;
}

}  // namespace irodori
