example: example.cpp DerivativeValue.hpp 
	g++ -std=gnu++20 -I /usr/include/eigen3 example.cpp -o example

tests: tests.cpp DerivativeValue.hpp
	g++ -std=gnu++20 -I /usr/include/eigen3 tests.cpp -o tests

test: tests
	@./tests; status=$$?; \
	if g++ -std=gnu++20 -I /usr/include/eigen3 -fsyntax-only compile_checks.cpp 2>/dev/null; \
	then echo "PASS  compile_checks.cpp"; \
	else echo "FAIL  compile_checks.cpp (does not compile)"; status=1; fi; \
	exit $$status

.PHONY: test
