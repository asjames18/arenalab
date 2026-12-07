CXX ?= g++
CXXFLAGS ?= -O3 -DNDEBUG -std=c++20 -Wall -Wextra

.PHONY: all test serve clean

all: bin/minpeak bin/fast_minimalloc

bin/minpeak: solvers/minpeak.cpp
	mkdir -p bin
	$(CXX) $(CXXFLAGS) $< -o $@

bin/fast_minimalloc: solvers/fast_minimalloc.cpp
	mkdir -p bin
	$(CXX) $(CXXFLAGS) $< -o $@

test: all
	PYTHONPATH=. python3 tests/test_arenalab.py

serve: all
	python3 server.py

clean:
	rm -rf bin __pycache__ tests/__pycache__
