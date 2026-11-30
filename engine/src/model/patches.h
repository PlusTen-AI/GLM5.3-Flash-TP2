// patches.h — runtime switches for the numbered patches listed in patches.def.
//   if (glm53f::patch::on(glm53f::patch::rdma_ar)) { … }
#pragma once
#include <string>

namespace glm53f::patch {

enum Id : int {
#define G53_PATCH(num, name, def, what) name = num,
#include "model/patches.def"
#undef G53_PATCH
  kNone = 0
};

bool on(Id id);           // patches.def default, overridden once by env G53_PATCHES ("+name,-name")
std::string active();     // "P001 rdma_ar, …" or "none" — logged once at engine start
void set(Id id, bool on); // tests: switch a patch inside one process (base vs patch comparisons)
void set(const std::string& name, bool on);
bool on(const std::string& name);  // by name (bindings); unknown name → fail

}  // namespace glm53f::patch
