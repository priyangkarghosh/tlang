# tlang for VS Code

Syntax highlighting for `.tlang` files: GLSL, attributes such as `[compute(64)]`, and `{{ NAME }}`.

GLSL's patterns are in the grammar, as VS Code highlights nothing where one that it includes isn't installed.
An `[...]` is an attribute only at the start of a line, so `data[gid]` isn't one.
An enum's value is highlighted where it is written as `Profile.RADIAL`, a capital then capitals: the grammar can't know
which names are enums.

## Install

Link this folder into VS Code's extensions, from PowerShell in the repository:

```powershell
New-Item -ItemType Junction -Path "$env:USERPROFILE\.vscode\extensions\vscode-tlang" -Target "$(Resolve-Path editors\vscode-tlang)"
```

Or make a package of it:

```powershell
cd editors\vscode-tlang
npx @vscode/vsce package
code --install-extension tlang-0.1.0.vsix
```

Then reload the window. If your settings have `"files.associations": {"*.tlang": "glsl"}`, remove it: it wins over an
extension.
