CXX := clang++
CXXFLAGS := -std=c++20 -O3 -Wall -Wextra -Werror -pthread
TARGET := qwen4_m5_gateway

all: $(TARGET)

$(TARGET): qwen4_m5_gateway.cpp
	$(CXX) $(CXXFLAGS) $< -o $@

clean:
	rm -f $(TARGET)

.PHONY: all clean
