{
  description = "rawdogging an llm using only tensorflow operations";

  inputs.nixpkgs.url = "github:NixOS/nixpkgs/nixpkgs-unstable";

  outputs =
    { nixpkgs, ... }:
    let
      forEachSystem = nixpkgs.lib.genAttrs [
        "aarch64-darwin"
        "aarch64-linux"
        "x86_64-linux"
      ];

      pythonFor =
        pkgs:
        pkgs.python3.withPackages (
          ps: with ps; [
            # Tensor operations and automatic differentiation
            torch
            numpy
            einops

            # Text processing, reference tokenization and compressed datasets
            regex
            tiktoken
            requests
            zstandard

            # Training, checkpoints and analysis
            tqdm
            safetensors
            matplotlib
            ipython
            ipykernel
            jupyterlab
            nbconvert
            pytest
          ]
        );
    in
    {
      devShells = forEachSystem (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in
        {
          default = pkgs.mkShell {
            packages = [
              (pythonFor pkgs)
              pkgs.ruff
              pkgs.nbstripout

              # PDF export with nbconvert and XeLaTeX
              pkgs.pandoc
              (pkgs.texliveSmall.withPackages (tex: with tex; [
                adjustbox
                enumitem
                pdfcol
                rsfs
                soul
                tcolorbox
                titling
              ]))
            ];
            PYTHONNOUSERSITE = "1";
          };
        }
      );

      checks = forEachSystem (
        system:
        let
          pkgs = nixpkgs.legacyPackages.${system};
        in
        {
          attention =
            pkgs.runCommand "check-causal-attention" { nativeBuildInputs = [ (pythonFor pkgs) ]; }
              ''
                python - <<'PY'
                import torch

                q, k, v = torch.randn(3, 4, 8, requires_grad=True).unbind()
                scores = (q @ k.T) / q.size(-1)**0.5
                future = torch.ones_like(scores, dtype=torch.bool).triu(1)
                weights = scores.masked_fill(future, -torch.inf).softmax(dim=-1)
                output = weights @ v
                torch.testing.assert_close(output[0], v[0])
                grads = torch.autograd.grad(output.square().mean(), (q, k, v))
                assert all(g.isfinite().all() for g in grads)
                PY
                touch "$out"
              '';
        }
      );
    };
}
