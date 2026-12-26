{
  description = "llm-quota development environment";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";
    flake-parts.url = "github:hercules-ci/flake-parts";
    treefmt-nix = {
      url = "github:numtide/treefmt-nix";
      inputs.nixpkgs.follows = "nixpkgs";
    };
    rust-overlay = {
      url = "github:oxalica/rust-overlay";
      inputs.nixpkgs.follows = "nixpkgs";
    };
  };

  outputs =
    inputs@{
      flake-parts,
      rust-overlay,
      treefmt-nix,
      ...
    }:
    flake-parts.lib.mkFlake { inherit inputs; } {
      systems = [
        "x86_64-linux"
        "aarch64-linux"
        "x86_64-darwin"
        "aarch64-darwin"
      ];

      perSystem =
        {
          system,
          self',
          ...
        }:
        let
          overlay = final: prev: {
            # Rewrite crates.io API download URLs to static.crates.io so Nix
            # sandboxed fetchurl avoids crates.io API redirects and rate limits.
            fetchurl =
              args:
              prev.fetchurl (
                if args ? url then
                  let
                    m = builtins.match "https://crates\\.io/api/v1/crates/([^/]+)/([^/]+)/download" args.url;
                  in
                  if m == null then
                    args
                  else
                    args
                    // {
                      url = "https://static.crates.io/crates/${builtins.elemAt m 0}/${builtins.elemAt m 0}-${builtins.elemAt m 1}.crate";
                    }
                else
                  args
              );
          };
          pkgs = import inputs.nixpkgs {
            inherit system;
            overlays = [
              overlay
              rust-overlay.overlays.default
            ];
          };
          # The minimal profile leaves out rust-docs, which no build or check uses.
          rustToolchain = pkgs.rust-bin.fromRustupToolchain (
            (fromTOML (builtins.readFile ./rust-toolchain.toml)).toolchain // { profile = "minimal"; }
          );
          rustPlatform = pkgs.makeRustPlatform {
            cargo = rustToolchain;
            rustc = rustToolchain;
          };
          treefmtEval = treefmt-nix.lib.evalModule pkgs {
            projectRootFile = "flake.nix";
            programs.nixfmt.enable = true;
            programs.rustfmt.enable = true;
            programs.rustfmt.package = rustToolchain;
          };
          crateSrc = pkgs.lib.fileset.toSource {
            root = ./.;
            fileset = pkgs.lib.fileset.unions [
              ./Cargo.toml
              ./Cargo.lock
              ./src
              ./tests
            ];
          };
        in
        {
          formatter = treefmtEval.config.build.wrapper;

          checks = {
            formatting = treefmtEval.config.build.check inputs.self;
            package = self'.packages.default;
          };

          packages.default = rustPlatform.buildRustPackage {
            pname = "llm-quota";
            version = (builtins.fromTOML (builtins.readFile ./Cargo.toml)).package.version;
            src = crateSrc;
            cargoLock.lockFile = ./Cargo.lock;
            meta.mainProgram = "llm-quota";
          };

          apps.default = {
            type = "app";
            meta.description = "Inspect AI subscription usage quotas through official CLI binaries";
            program = "${pkgs.lib.getExe' self'.packages.default "llm-quota"}";
          };

          devShells.default = pkgs.mkShell {
            packages = [ rustToolchain ];
          };
        };
    };
}
