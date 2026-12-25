CXX ?= clang++
CXXFLAGS ?= -O3 -Wall -Wextra -Werror -std=c++20 -march=native
SANFLAGS ?= -O2 -g -Wall -Wextra -Werror -std=c++20 -fsanitize=address,undefined
PYTHON ?= python3

BINS = cpp/solve_nl_exact cpp/solve_mmnl_exact cpp/solve_mmnl_general

.PHONY: all build run verify benchmark-extensions test-adversarial figures clean fetch

all: build run verify benchmark-extensions figures test-adversarial

fetch:
	./scripts/fetch_upstream.sh

build: $(BINS)

cpp/solve_nl_exact: cpp/solve_nl_exact.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

cpp/solve_mmnl_exact: cpp/solve_mmnl_exact.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

cpp/solve_mmnl_general: cpp/solve_mmnl_general.cpp
	$(CXX) $(CXXFLAGS) -o $@ $<

cpp/solve_nl_exact_san: cpp/solve_nl_exact.cpp
	$(CXX) $(SANFLAGS) -o $@ $<

run: build
	$(PYTHON) scripts/run_all_exact.py

verify: run
	$(PYTHON) scripts/verify_all.py
	$(PYTHON) scripts/verify_upstream_bugs.py

benchmark-extensions: build
	$(PYTHON) scripts/benchmark_classical_nl.py
	$(PYTHON) scripts/benchmark_fullrank_mmnl.py

test-adversarial: cpp/solve_nl_exact cpp/solve_nl_exact_san
	$(PYTHON) scripts/test_adversarial_nl.py cpp/solve_nl_exact
	$(PYTHON) scripts/test_adversarial_nl.py cpp/solve_nl_exact_san

figures:
	$(PYTHON) scripts/generate_report_assets.py

clean:
	rm -f $(BINS) cpp/solve_nl_exact_san
	rm -f results/mmnl_exact_results.json results/nl_exact_results.json
	rm -f results/classical_nl_generality.json results/fullrank_mmnl_benchmark.json
	rm -f results/nl_improved_bks.csv results/nl_new_world_records.csv results/benchmark_summary.csv
	rm -rf docs/figures
