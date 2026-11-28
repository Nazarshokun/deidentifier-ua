; Inno Setup script: a per-user installer for the Windows desktop app.
; Built in CI (.github/workflows/desktop-build.yml) after PyInstaller.
; Per-user install (no administrator rights), Start-menu and desktop shortcuts.

#define AppName "Deidentifier"
#define AppVersion "0.6.0"

[Setup]
AppId={{6F1C2B7A-3E54-4D8B-9C2E-5A7D1E0B4F21}
AppName={#AppName}
AppVersion={#AppVersion}
AppPublisher=Deidentifier
DefaultDirName={localappdata}\Programs\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
PrivilegesRequired=lowest
OutputDir=..\build\desktop
OutputBaseFilename=Deidentifier-setup
Compression=lzma2
SolidCompression=yes
WizardStyle=modern
ArchitecturesInstallIn64BitMode=x64compatible
UninstallDisplayIcon={app}\Deidentifier.exe

[Languages]
Name: "ukrainian"; MessagesFile: "compiler:Languages\Ukrainian.isl"
Name: "english"; MessagesFile: "compiler:Default.isl"

[Tasks]
Name: "desktopicon"; Description: "{cm:CreateDesktopIcon}"; GroupDescription: "{cm:AdditionalIcons}"

[Files]
Source: "..\build\desktop\dist\Deidentifier\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "README.uk.md"; DestDir: "{app}"; DestName: "ІНСТРУКЦІЯ.md"; Flags: ignoreversion

[Icons]
Name: "{group}\{#AppName}"; Filename: "{app}\Deidentifier.exe"
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\Deidentifier.exe"; Tasks: desktopicon

[Run]
Filename: "{app}\Deidentifier.exe"; Description: "{cm:LaunchProgram,{#AppName}}"; Flags: nowait postinstall skipifsilent
