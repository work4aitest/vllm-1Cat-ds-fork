// SPDX-License-Identifier: Apache-2.0
// SPDX-FileCopyrightText: Copyright contributors to the vLLM project
#pragma once

#include <fcntl.h>
#include <sys/stat.h>
#include <unistd.h>

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <memory>
#include <stdexcept>
#include <string>
#include <thread>
#include <cstdlib>
#include <algorithm>
#include <unordered_map>
#include <vector>

namespace vllm::gguf {

struct SharedEngramTable {
  int fd;
  uint64_t offset, rows;
};

// Two independently prefetched table channels, one raw row buffer per table.
// Each GPU writes its own request record and consumption sequence. The CPU
// lane never calls CUDA; it publishes readiness only after all preads and
// duplicate-row scatters complete. A buffer is reused only after all ranks
// consume its previous sequence.
class SharedEngramReader {
 public:
  static constexpr uint64_t kChannels = 2, kRanks = 4, kHeader = 8;


  static uint64_t rank_words(uint64_t maximum) { return maximum + 8; }
  static uint64_t channel_words(uint64_t maximum) {
    return kHeader + kRanks * rank_words(maximum);
  }
  static uint64_t control_words(uint64_t maximum) {
    return kChannels * channel_words(maximum);
  }

  SharedEngramReader(uint8_t* data, uint64_t bytes, uint64_t* control,
                     uint64_t maximum, uint64_t row_bytes,
                     std::vector<SharedEngramTable> tables, uint64_t timeout_ns)
      : data_(data),
        control_(control),
        maximum_(maximum),
        row_bytes_(row_bytes),
        timeout_(timeout_ns),
        tables_(std::move(tables)) {
    if (!data || !control || reinterpret_cast<uintptr_t>(control) % 64 ||
        !maximum || maximum > 16384 * 24 || (row_bytes != 144 && row_bytes != 264) ||
        tables_.size() != kChannels || !timeout_ ||
        bytes < kChannels * maximum * row_bytes)
      throw std::invalid_argument("invalid shared Engram geometry");
    try {
      for (const auto& table : tables_) {
        struct stat info{};
        if (table.fd < 0 || !table.rows || fstat(table.fd, &info) ||
            info.st_size < 0 || table.offset > uint64_t(info.st_size) ||
            table.rows > (uint64_t(info.st_size) - table.offset) / row_bytes)
          throw std::invalid_argument("shared Engram table exceeds its file");
        const int fd = fcntl(table.fd, F_DUPFD_CLOEXEC, 0);
        if (fd < 0)
          throw std::runtime_error("cannot duplicate Engram source fd");
        fds_.push_back(fd);
      }
      std::fill_n(control_, control_words(maximum), 0);
      // A short decode reads at most 144 rows per channel. Creating and
      // joining eight threads for each batch can outlast the cached reads.
      // Keep the same bounded I/O parallelism for both hot and cold rows.
      // Cold rows are random 144-byte NVMe reads: queue depth (threads)
      // bounds IOPS. VLLM_V41_ENGRAM_READERS overrides the default.
      size_t readers = 64;
      if (const char* v = std::getenv("VLLM_V41_ENGRAM_READERS"))
        readers = std::max(1, std::atoi(v));
      for (size_t i = 0; i < readers; ++i)
        readers_.emplace_back([this] { read_worker(); });
      thread_ = std::thread([this] { run(); });
    } catch (...) {
      stop_readers();
      for (int fd : fds_) close(fd);
      throw;
    }
  }

  ~SharedEngramReader() {
    stop();
    for (int fd : fds_) close(fd);
  }

  void stop() {
    stopped_.store(true, std::memory_order_release);
    if (thread_.joinable()) thread_.join();
    stop_readers();
    for (size_t c = 0; c < kChannels; ++c) store(header(c) + 1, 1);
    // Shutdown retires both channels: peers must see the failure flag, and
    // alive() must stop claiming service once the thread is gone.
    std::lock_guard<std::mutex> guard(mutex_);
    retired_[0] = retired_[1] = true;
  }

  std::string error() {
    std::lock_guard<std::mutex> guard(mutex_);
    return error_;
  }

  // True while the reader can still serve something: the owning thread is
  // alive and at least one channel has not been retired by a failed batch.
  bool alive() {
    std::lock_guard<std::mutex> guard(mutex_);
    return !retired_[0] || !retired_[1];
  }

 private:
  // One drain of one request. Owned jointly by the coordinator and the workers:
  // a worker that outlives its coordinator (blocked in pread on a wedged
  // device) keeps the batch alive instead of dereferencing a dead stack frame,
  // and charges its completion to the batch it actually served rather than to
  // whichever batch is current when it finally returns.
  // Completion is defined by rows processed, never by workers returning. A
  // worker wedged in an uninterruptible pread on one channel would otherwise
  // hold every later batch hostage on all channels.
  struct ReadBatch {
    std::vector<std::pair<uint64_t, uint64_t>> unique, duplicate;
    std::atomic<size_t> next{0};
    std::atomic<size_t> completed{0};
    std::atomic<bool> failed{false};

    bool done() const {
      return failed.load(std::memory_order_acquire) ||
             completed.load(std::memory_order_acquire) >= unique.size();
    }
  };

  static uint64_t now() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
               std::chrono::steady_clock::now().time_since_epoch())
        .count();
  }
  static uint64_t load(const uint64_t* p) {
    return __atomic_load_n(p, __ATOMIC_ACQUIRE);
  }
  static void store(uint64_t* p, uint64_t v) {
    __atomic_store_n(p, v, __ATOMIC_RELEASE);
  }
  uint64_t* header(size_t c) { return control_ + c * channel_words(maximum_); }
  uint64_t* rank(size_t c, size_t r) {
    return header(c) + kHeader + r * rank_words(maximum_);
  }
  void check(uint64_t begin) {
    if (stopped_.load(std::memory_order_acquire))
      throw std::runtime_error("shared Engram reader stopped during request");
    if (now() - begin >= timeout_)
      throw std::runtime_error(
          "shared Engram peers did not complete the request in time");
  }

  void stop_readers() {
    {
      std::lock_guard<std::mutex> guard(read_mutex_);
      readers_stopped_ = true;
    }
    read_ready_.notify_all();
    for (auto& reader : readers_)
      if (reader.joinable()) reader.join();
  }

  void read_worker() {
    uint64_t completed = 0;
    std::unique_lock<std::mutex> guard(read_mutex_);
    for (;;) {
      read_ready_.wait(guard, [&] {
        return readers_stopped_ || read_generation_ != completed;
      });
      if (readers_stopped_) return;
      completed = read_generation_;
      // Capture this generation's work while holding the lock, then charge the
      // completion to the batch actually served. A worker that returns late --
      // from a pread wedged on a stalled device -- must not decrement the count
      // of whichever batch happens to be current by then, or a healthy channel
      // would publish rows it never finished reading.
      auto task = read_task_;
      guard.unlock();
      task();
      guard.lock();
    }
  }

  void read_rows(size_t channel, uint64_t count, uint64_t begin) {
    auto* raw = data_ + channel * maximum_ * row_bytes_;
    const auto* ids = rank(channel, 0) + 8;
    std::unordered_map<uint64_t, uint64_t> first;
    // Heap-shared so a worker that outlives this frame (blocked in pread on a
    // wedged device) owns its own copy of what it reads. Unwinding while a
    // worker still dereferenced stack state was the use-after-free hazard; with
    // shared ownership the abandoned batch is simply reclaimed by the last
    // worker to exit, whenever that happens.
    auto batch = std::make_shared<ReadBatch>();
    auto& unique = batch->unique;
    auto& duplicate = batch->duplicate;
    first.reserve(count);
    unique.reserve(count);
    for (uint64_t i = 0; i < count; ++i) {
      if (ids[i] >= tables_[channel].rows)
        throw std::runtime_error("shared Engram row id outside table");
      const auto inserted = first.emplace(ids[i], i);
      if (inserted.second)
        unique.emplace_back(ids[i], i);
      else
        duplicate.emplace_back(i, inserted.first->second);
    }
    std::sort(unique.begin(), unique.end());
    {
      std::lock_guard<std::mutex> guard(read_mutex_);
      auto* raw_rows = raw;
      const auto row_bytes = row_bytes_;
      const auto fd = fds_[channel];
      const auto table_offset = tables_[channel].offset;
      read_task_ = [this, batch, raw_rows, row_bytes, fd, table_offset] {
        for (;;) {
          const size_t i = batch->next.fetch_add(1, std::memory_order_relaxed);
          if (i >= batch->unique.size() ||
              batch->failed.load(std::memory_order_acquire))
            break;
          const auto [row, output] = batch->unique[i];
          auto* target = raw_rows + output * row_bytes;
          uint64_t offset = table_offset + row * row_bytes;
          uint64_t left = row_bytes;
          while (left) {
            const auto got = pread(fd, target, left, off_t(offset));
            if (got <= 0) {
              batch->failed.store(true, std::memory_order_release);
              break;
            }
            left -= uint64_t(got);
            offset += uint64_t(got);
            target += got;
          }
          if (batch->completed.fetch_add(1, std::memory_order_acq_rel) + 1 ==
              batch->unique.size())
            read_done_.notify_all();
        }
      };
      ++read_generation_;
    }
    read_ready_.notify_all();
    {
      std::unique_lock<std::mutex> guard(read_mutex_);
      // The budget tracks progress, never throughput: every completed row
      // renews the window, so a healthy-but-slow source finishes no matter how
      // long it takes, while a stalled one is cut off after one window.
      auto deadline = now() + timeout_;
      auto seen = batch->completed.load(std::memory_order_acquire);
      while (!batch->done()) {
        if (stopped_.load(std::memory_order_acquire)) {
          batch->failed.store(true, std::memory_order_release);
          throw std::runtime_error("shared Engram reader stopped during request");
        }
        // Poll progress in short slices instead of sleeping until the deadline:
        // a fixed-capacity row set finishes in a few slices, and this keeps the
        // renewal responsive without an atomic notify per row.
        const auto left = deadline > now() ? deadline - now() : 0;
        const auto slice = std::min<uint64_t>(left, 50'000'000);
        read_done_.wait_for(guard, std::chrono::nanoseconds(slice));
        if (batch->done()) break;
        const auto done = batch->completed.load(std::memory_order_acquire);
        if (done != seen) {
          seen = done;
          deadline = now() + timeout_;
          continue;
        }
        if (now() >= deadline) {
          // Signal cancellation and give the workers a bounded window to exit.
          // They own the batch through the shared_ptr, so a worker still stuck
          // in pread keeps reading into its own heap buffer instead of into a
          // dead frame -- but its bytes must not be published, so the channel
          // is retired by the caller and the answer is discarded.
          batch->failed.store(true, std::memory_order_release);
          throw std::runtime_error(
              "shared Engram source stopped making progress");
        }
      }
    }
    if (batch->failed.load(std::memory_order_acquire))
      throw std::runtime_error("shared Engram source returned a short read");
    for (const auto& [to, from] : batch->duplicate)
      std::memcpy(raw + to * row_bytes_, raw + from * row_bytes_, row_bytes_);
    auto* h = header(channel);
    h[2] = batch->unique.size();
    h[3] = batch->unique.size() * row_bytes_;
    h[4] = now() - begin;
    h[5] = count;
  }

  void run() {
    std::array<uint64_t, kChannels> sequence{1, 1}, waiting_since{0, 0};
    while (!stopped_.load(std::memory_order_acquire)) {
      bool work = false, live = false;
      for (size_t c = 0; c < kChannels; ++c) {
        if (retired_[c]) continue;
        live = true;
        // One batch failing must not take the other channel down with it. A
        // failed channel is retired and its peers see a failure flag, so they
        // report an error instead of waiting for a sequence that never lands.
        try {
          bool all = true, consumed = true;
          for (size_t r = 0; r < kRanks; ++r) {
            auto* request = rank(c, r);
            const auto tag = load(request);
            if (tag > sequence[c])
              throw std::runtime_error("shared Engram sequence skipped");
            if (tag == sequence[c] && !waiting_since[c]) waiting_since[c] = now();
            all &= tag == sequence[c];
            consumed &= load(request + 1) == sequence[c] - 1;
          }
          if (!waiting_since[c]) continue;
          // Peers publish all ranks at once, then block: this window covers
          // only their arrival and the previous batch's consumption ack, so
          // it never eats into the time the rows themselves need to drain.
          check(waiting_since[c]);
          if (!all || !consumed) continue;
          const auto count = rank(c, 0)[2];
          if (!count || count > maximum_)
            throw std::runtime_error("invalid shared Engram row count");
          for (size_t r = 1; r < kRanks; ++r) {
            if (rank(c, r)[2] != count ||
                !std::equal(rank(c, 0) + 8, rank(c, 0) + 8 + count,
                            rank(c, r) + 8))
              throw std::runtime_error(
                  "shared Engram ranks requested different rows");
          }
          read_rows(c, count, waiting_since[c]);
          store(header(c), sequence[c]);
          ++sequence[c];
          waiting_since[c] = 0;
          work = true;
        } catch (const std::exception& e) {
          retire(c, e.what());
        }
      }
      if (!live) return;  // Both channels retired; nothing left to serve.
      if (!work) std::this_thread::sleep_for(std::chrono::microseconds(10));
    }
  }

  // Stop serving one channel after an unrecoverable batch. The other channel
  // keeps running, so a single bad batch costs a request instead of the whole
  // process. Peers polling this channel see the failure flag and surface it.
  void retire(size_t c, const char* what) {
    {
      std::lock_guard<std::mutex> guard(mutex_);
      error_ = what;
      retired_[c] = true;
    }
    store(header(c) + 1, 1);
  }

  uint8_t* data_;
  uint64_t* control_;
  uint64_t maximum_, row_bytes_, timeout_;
  std::vector<SharedEngramTable> tables_;
  std::vector<int> fds_;
  std::atomic<bool> stopped_{false};
  std::thread thread_;
  std::vector<std::thread> readers_;
  std::mutex read_mutex_;
  std::condition_variable read_ready_, read_done_;
  std::function<void()> read_task_;
  uint64_t read_generation_ = 0;
  bool readers_stopped_ = false;
  std::mutex mutex_;
  std::string error_;
  // Written only by run() and always under mutex_, which is also how alive()
  // observes it. Retiring a channel stops serving it without killing the rest.
  std::array<bool, kChannels> retired_{};
};
}  // namespace vllm::gguf
