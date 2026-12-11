{
  description = "devshell to build mm.elf at single and double precision";

  inputs = {
    nixpkgs.url = "github:NixOS/nixpkgs/nixos-unstable";
  };

  outputs = { self, nixpkgs, ... }@inputs:
    let
      system = "x86_64-linux";
      pkgs = nixpkgs.legacyPackages.${system};
      # The unwrapped RISC-V clang+lld from LLVM 21 (matches the engine's build),
      # not the nix stdenv wrapper: the wrapped clang chokes on the guest's
      # -fzero-call-used-regs. stdenvNoCC keeps the toolchain out of the build.
      llvm = pkgs.llvmPackages_21;
    in
    {
      devShells.${system}.default = pkgs.stdenvNoCC.mkDerivation {
        name = "mm-guest-devshell";
        nativeBuildInputs = [
          llvm.clang-unwrapped
          llvm.lld
          llvm.bintools-unwrapped
          pkgs.cmake
          pkgs.ninja
          pkgs.python3
        ];
        shellHook = ''
          export PATH=${llvm.clang-unwrapped}/bin:${llvm.lld}/bin:${llvm.bintools-unwrapped}/bin:${pkgs.cmake}/bin:${pkgs.ninja}/bin:$PATH
          echo "clang $(clang --version | head -1) lld $(lld --version | head -1)"
          echo "riscv targets: $(clang --print-targets | grep -c riscv)"
          echo "use: nix develop .  ->  sh tools/build-guest.sh <work> <src> mm double|single"
        '';
      };
    };
}
