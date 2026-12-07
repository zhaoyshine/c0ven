// Archived experiment: a swap round's copies on one regular list a card. See README.md.
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "ze/ze.h"

namespace engine::alchemist {

class SwapCopyLists {
 public:
  SwapCopyLists(ze::Runtime &rt, uint32_t cards, bool copy_engine = false) {
    for (uint32_t c = 0; c < cards; c++)
      lists_.push_back(std::make_unique<ze::List>(rt, c, ze::List::regular, copy_engine));
  }

  ze::List &card(uint32_t c) { return *lists_.at(c); }

  void flush() {
    for (auto &l : lists_) l->close();
    for (auto &l : lists_) l->execute();
    for (auto &l : lists_) l->synchronize();
  }

 private:
  std::vector<std::unique_ptr<ze::List>> lists_;
};

}  // namespace engine::alchemist
