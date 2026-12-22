.PHONY: check fmt clippy test

check: fmt clippy test

fmt:
	nix fmt -- --ci

clippy:
	cargo clippy --locked --all-targets --all-features -- -D warnings

test:
	cargo test --locked --all-features
