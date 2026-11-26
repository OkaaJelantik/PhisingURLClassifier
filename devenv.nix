{ pkgs, ... }:

{
  languages.python = {
    enable = true;
    package = pkgs.python312;
    manylinux.enable = true;
    venv.enable = true;
    uv = {
      enable = true;
      sync.enable = true;
    };
  };

  enterShell = ''
    echo "Phishing Classification env ready (Python 3.12 + uv + Jupyter)"
  '';
}
