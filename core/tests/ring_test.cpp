#include <cstdio>

#include "prof/ring.h"

namespace {

int failures = 0;

void check(bool ok, const char *what) {
  if (!ok) {
    std::fprintf(stderr, "FAIL %s\n", what);
    failures++;
  }
}

}  // namespace

int main() {
  engine::prof::Ring<int> r(4);
  int v = 0;
  check(!r.pop(v), "empty pop");
  for (int i = 0; i < 4; i++) check(r.try_push(i), "push until full");
  check(!r.try_push(4), "full push");
  for (int i = 0; i < 4; i++) {
    check(r.pop(v) && v == i, "pop in order");
  }
  for (int i = 4; i < 8; i++) check(r.try_push(i), "push after wrap");
  for (int i = 4; i < 8; i++) check(r.pop(v) && v == i, "pop after wrap");
  check(!r.pop(v), "empty after wrap");
  return failures ? 1 : 0;
}
