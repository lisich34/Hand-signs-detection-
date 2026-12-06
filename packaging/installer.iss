; Inno Setup recipe: ISCC packaging\installer.iss   (after PyInstaller)
; Installs for the current user only, so no administrator password is needed.
#define Version "0.6.0"

[Setup]
AppId={{6F0C5B0E-6B0B-4E0A-9C55-3B1B7A4D2E61}
AppName=GestureCam
AppVersion={#Version}
DefaultDirName={autopf}\GestureCam
DisableProgramGroupPage=yes
DisableDirPage=yes
PrivilegesRequired=lowest
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
SourceDir=..
OutputDir=dist
OutputBaseFilename=GestureCam-Setup
SetupIconFile=packaging\gesturecam.ico
UninstallDisplayIcon={app}\GestureCam.exe
Compression=lzma2
SolidCompression=yes
WizardStyle=modern

[InstallDelete]
Type: filesandordirs; Name: "{app}\_internal"

[Files]
Source: "dist\GestureCam\*"; DestDir: "{app}"; Flags: recursesubdirs ignoreversion

[Icons]
Name: "{autoprograms}\GestureCam"; Filename: "{app}\GestureCam.exe"
Name: "{autodesktop}\GestureCam"; Filename: "{app}\GestureCam.exe"

[Run]
Filename: "{app}\GestureCam.exe"; Description: "Start GestureCam"; Flags: nowait postinstall skipifsilent
