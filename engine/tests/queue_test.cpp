// Queue correctness under contention (CLAUDE.md 7.4), including
// multi-producer/multi-consumer stress for BlockingQueue and the intended
// single-producer/single-consumer stress for SpscRingBuffer. Run this
// binary under ThreadSanitizer (the cpp-tsan CI job, or locally with
// -DFRAMEFORGE_ENABLE_TSAN=ON) to catch any data race, not just the
// functional correctness checked here.
#include <atomic>
#include <chrono>
#include <memory>
#include <numeric>
#include <string>
#include <thread>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "frameforge/queue.hpp"

// ---------- BlockingQueue ----------

TEST(BlockingQueue, SingleThreadFifoOrder) {
  frameforge::BlockingQueue<int> q(4);
  for (int i = 0; i < 4; ++i) ASSERT_TRUE(q.Push(i));
  for (int i = 0; i < 4; ++i) {
    auto v = q.Pop();
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, i);
  }
}

TEST(BlockingQueue, CloseWakesBlockedPopAndReturnsNullopt) {
  frameforge::BlockingQueue<int> q(1);
  std::thread popper([&] {
    auto v = q.Pop();
    EXPECT_FALSE(v.has_value());
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  q.Close();
  popper.join();
}

TEST(BlockingQueue, CloseWakesBlockedPushAndReturnsFalse) {
  frameforge::BlockingQueue<int> q(1);
  ASSERT_TRUE(q.Push(1));  // fill it
  std::atomic<bool> push_returned{false};
  std::thread pusher([&] {
    bool ok = q.Push(2);  // blocks: queue full
    EXPECT_FALSE(ok);
    push_returned = true;
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(20));
  q.Close();
  pusher.join();
  EXPECT_TRUE(push_returned.load());
}

TEST(BlockingQueue, ContentionStressPreservesAllItems) {
  constexpr int kProducers = 4;
  constexpr int kConsumers = 4;
  constexpr int kItemsPerProducer = 2000;
  frameforge::BlockingQueue<int> q(16);

  std::vector<std::thread> producers;
  for (int p = 0; p < kProducers; ++p) {
    producers.emplace_back([&, p] {
      for (int i = 0; i < kItemsPerProducer; ++i) {
        q.Push(p * kItemsPerProducer + i);
      }
    });
  }

  std::atomic<long long> sum{0};
  std::atomic<int> count{0};
  std::vector<std::thread> consumers;
  for (int c = 0; c < kConsumers; ++c) {
    consumers.emplace_back([&] {
      while (auto v = q.Pop()) {
        sum += *v;
        ++count;
      }
    });
  }

  for (auto& t : producers) t.join();
  q.Close();
  for (auto& t : consumers) t.join();

  long long expected_sum = 0;
  for (int i = 0; i < kProducers * kItemsPerProducer; ++i) expected_sum += i;

  EXPECT_EQ(count.load(), kProducers * kItemsPerProducer);
  EXPECT_EQ(sum.load(), expected_sum);
}

// ---------- SpscRingBuffer ----------

TEST(SpscRingBuffer, CapacityRoundsUpToPowerOfTwo) {
  frameforge::SpscRingBuffer<int> rb(5);
  EXPECT_EQ(rb.Capacity(), 8u);
}

TEST(SpscRingBuffer, FifoOrderSingleThread) {
  frameforge::SpscRingBuffer<int> rb(4);
  for (int i = 0; i < 4; ++i) ASSERT_TRUE(rb.TryPush(i));
  EXPECT_FALSE(rb.TryPush(99));  // full
  for (int i = 0; i < 4; ++i) {
    auto v = rb.TryPop();
    ASSERT_TRUE(v.has_value());
    EXPECT_EQ(*v, i);
  }
  EXPECT_FALSE(rb.TryPop().has_value());  // empty
}

// Regression: TryPush used to take its argument by value, so a push that
// failed because the ring was full had already moved the caller's object
// into the parameter and destroyed it. A retry then pushed a moved-from
// (empty) object. int items cannot show this -- moving an int copies it.
TEST(SpscRingBuffer, FailedPushDoesNotConsumeMovedItem) {
  frameforge::SpscRingBuffer<std::string> rb(2);
  ASSERT_TRUE(rb.TryPush(std::string("a")));
  ASSERT_TRUE(rb.TryPush(std::string("b")));
  std::string payload = "payload that must survive a failed push";
  EXPECT_FALSE(rb.TryPush(std::move(payload)));  // full
  EXPECT_EQ(payload, "payload that must survive a failed push");
  ASSERT_TRUE(rb.TryPop().has_value());
  EXPECT_TRUE(rb.TryPush(std::move(payload)));
  ASSERT_TRUE(rb.TryPop().has_value());
  auto last = rb.TryPop();
  ASSERT_TRUE(last.has_value());
  EXPECT_EQ(*last, "payload that must survive a failed push");
}

// The pipeline's BlockingSpsc retries TryPush(std::move(item)) until it
// succeeds; with a small ring and a move-only payload, every item must
// arrive intact and in order.
TEST(SpscRingBuffer, RetryPushOfMoveOnlyItemsLosesNothingUnderContention) {
  constexpr int kItems = 50000;
  frameforge::SpscRingBuffer<std::unique_ptr<int>> rb(4);

  std::thread producer([&] {
    for (int i = 0; i < kItems; ++i) {
      auto item = std::make_unique<int>(i);
      while (!rb.TryPush(std::move(item))) {
        std::this_thread::yield();
      }
    }
  });

  std::vector<int> received;
  received.reserve(kItems);
  int nulls = 0;
  std::thread consumer([&] {
    while (static_cast<int>(received.size()) + nulls < kItems) {
      if (auto v = rb.TryPop()) {
        if (*v) {
          received.push_back(**v);
        } else {
          ++nulls;
        }
      }
    }
  });

  producer.join();
  consumer.join();

  EXPECT_EQ(nulls, 0) << "moved-from items were pushed after failed TryPush calls";
  ASSERT_EQ(static_cast<int>(received.size()), kItems);
  for (int i = 0; i < kItems; ++i) {
    ASSERT_EQ(received[i], i) << "order violated at index " << i;
  }
}

TEST(SpscRingBuffer, ProducerConsumerStressPreservesOrderAndCount) {
  constexpr int kItems = 200000;
  frameforge::SpscRingBuffer<int> rb(256);

  std::thread producer([&] {
    int i = 0;
    while (i < kItems) {
      if (rb.TryPush(i))
        ++i;
    }
  });

  std::vector<int> received;
  received.reserve(kItems);
  std::thread consumer([&] {
    while (static_cast<int>(received.size()) < kItems) {
      if (auto v = rb.TryPop()) {
        received.push_back(*v);
      }
    }
  });

  producer.join();
  consumer.join();

  ASSERT_EQ(static_cast<int>(received.size()), kItems);
  for (int i = 0; i < kItems; ++i) {
    ASSERT_EQ(received[i], i) << "order violated at index " << i;
  }
}

// Backoff: the pipeline's wait strategy. The old pure yield-spin is exactly
// "never sleeps"; these pin that it yields first, then sleeps with a capped,
// doubling interval, and starts over after Reset().
TEST(Backoff, YieldsFirstThenSleepsWithCappedDoubling) {
  using std::chrono::microseconds;
  frameforge::Backoff b;
  for (int i = 0; i < frameforge::Backoff::kSpinYields; ++i) {
    ASSERT_EQ(b.Next(), microseconds{0}) << "call " << i;
  }
  EXPECT_EQ(b.Next(), frameforge::Backoff::kMinSleep);
  EXPECT_EQ(b.Next(), frameforge::Backoff::kMinSleep * 2);
  microseconds last{0};
  for (int i = 0; i < 20; ++i) last = b.Next();
  EXPECT_EQ(last, frameforge::Backoff::kMaxSleep);
}

TEST(Backoff, ResetStartsOverWithYields) {
  frameforge::Backoff b;
  for (int i = 0; i < frameforge::Backoff::kSpinYields + 5; ++i) b.Next();
  ASSERT_GT(b.Next().count(), 0);
  b.Reset();
  EXPECT_EQ(b.Next().count(), 0);
}

// An idle consumer waiting with Backoff must still see an item pushed after
// it has gone to sleep, and promptly (well under a pipeline work item).
TEST(Backoff, SleepingConsumerStillReceivesLateItem) {
  frameforge::SpscRingBuffer<int> ring(2);
  std::atomic<bool> got{false};
  std::thread consumer([&] {
    frameforge::Backoff b;
    while (true) {
      if (auto v = ring.TryPop()) {
        EXPECT_EQ(*v, 42);
        got = true;
        return;
      }
      b.Pause();
    }
  });
  std::this_thread::sleep_for(std::chrono::milliseconds(30));  // consumer is now sleeping
  auto t0 = std::chrono::steady_clock::now();
  ASSERT_TRUE(ring.TryPush(42));
  consumer.join();
  auto waited = std::chrono::steady_clock::now() - t0;
  EXPECT_TRUE(got.load());
  EXPECT_LT(waited, std::chrono::milliseconds(50));
}
