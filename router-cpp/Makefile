CXX := clang++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -pthread
TARGET := qwen4_m5_gateway
TEST_SPLH := test_splh
TEST_BPE := test_qwen4_bpe

all: $(TARGET) $(TEST_SPLH) $(TEST_BPE)

$(TARGET): qwen4_m5_gateway.cpp splh_protocol.hpp qwen4_bpe.hpp qwen4_unicode_tables.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(TEST_SPLH): test_splh.cpp splh_protocol.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

$(TEST_BPE): test_qwen4_bpe.cpp qwen4_bpe.hpp qwen4_unicode_tables.hpp
	$(CXX) $(CXXFLAGS) $< -o $@

test: all
	./$(TEST_SPLH)
	./$(TEST_BPE)
	python3 test_gateway.py
	python3 test_direct_splh_gateway.py

clean:
	rm -f $(TARGET) $(TEST_SPLH) $(TEST_BPE)

.PHONY: all test clean
