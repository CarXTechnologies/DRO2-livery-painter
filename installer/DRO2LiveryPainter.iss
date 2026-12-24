; DRO2 Livery Painter - Inno Setup 6 script. Built by installer/build.py (it passes the defines below).
; Setup.exe carries the complete program with its Python and libraries, nothing is downloaded.
; /NOSHORTCUTS (for testing) installs without Start menu / desktop shortcuts.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef StageDir
  #define StageDir "..\build\stage"
#endif
#ifndef OutDir
  #define OutDir "..\build\out"
#endif
#ifndef DirLimit
  #define DirLimit "120"
#endif
#ifndef RootDir
  #define RootDir ".."
#endif

#define AppName "DRO2 Livery Painter"

[Setup]
AppId={{6B1F3C2E-7A49-4D8B-9E25-0C4D2F7A1B93}
AppName={#AppName}
AppVersion={#AppVersion}
AppVerName={#AppName} {#AppVersion}
AppPublisher=CarX Technologies
AppPublisherURL=https://github.com/CarXTechnologies/DRO2-livery-painter
AppSupportURL=https://github.com/CarXTechnologies/DRO2-livery-painter/issues
VersionInfoVersion={#AppVersion}
; per-user install: no administrator rights needed, the program folder stays writable
PrivilegesRequired=lowest
DefaultDirName={autopf}\{#AppName}
DefaultGroupName={#AppName}
DisableProgramGroupPage=yes
ArchitecturesAllowed=x64compatible
ArchitecturesInstallIn64BitMode=x64compatible
MinVersion=10.0
WizardStyle=modern
ShowLanguageDialog=yes
LanguageDetectionMethod=uilanguage
SetupIconFile={#RootDir}\assets\icons\app.ico
UninstallDisplayIcon={app}\assets\icons\app.ico
UninstallDisplayName={#AppName}
OutputDir={#OutDir}
OutputBaseFilename=DRO2LiveryPainter-Setup-{#AppVersion}
Compression=lzma2/ultra64
SolidCompression=yes
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[CustomMessages]
english.DesktopIcon=Create a desktop shortcut
english.RunApp=Start DRO2 Livery Painter
english.PathTooLong=The folder path is too long (%1 characters). Some program files have long names - choose a folder with a path of up to %2 characters, for example the suggested one.

russian.DesktopIcon=Создать ярлык на рабочем столе
russian.RunApp=Запустить DRO2 Livery Painter
russian.PathTooLong=Слишком длинный путь к папке (%1 символов). У некоторых файлов программы длинные имена - выберите папку с путем до %2 символов, например предложенную.

[Tasks]
Name: "desktopicon"; Description: "{cm:DesktopIcon}"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\livery_app.py"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\icons\app.ico"; AppUserModelID: "CarX.DRO2LiveryPainter"; Check: WantShortcuts
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\livery_app.py"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\icons\app.ico"; AppUserModelID: "CarX.DRO2LiveryPainter"; Tasks: desktopicon; Check: WantShortcuts

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\livery_app.py"""; WorkingDir: "{app}"; Description: "{cm:RunApp}"; Flags: nowait postinstall skipifsilent

[InstallDelete]
; files of older versions
Type: filesandordirs; Name: "{app}\__pycache__"
Type: files; Name: "{app}\livery_optimizer.py"
Type: files; Name: "{app}\setup_deps.py"
Type: files; Name: "{app}\install_log.txt"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: files; Name: "{app}\install_log.txt"
Type: filesandordirs; Name: "{localappdata}\{#AppName}\temp"
Type: filesandordirs; Name: "{localappdata}\{#AppName}\previews"

[Code]
function WantShortcuts(): Boolean;
begin
  Result := ExpandConstant('{param:NOSHORTCUTS|x}') = 'x';
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  { Windows limits a full path to 260 characters }
  if (CurPageID = wpSelectDir) and (Length(WizardDirValue) > {#DirLimit}) then
  begin
    SuppressibleMsgBox(FmtMessage(CustomMessage('PathTooLong'), [IntToStr(Length(WizardDirValue)), '{#DirLimit}']), mbError, MB_OK, IDOK);
    Result := False;
  end;
end;

{ Our own Python folder (libraries.txt marks it) is replaced as a whole: versions up to 1.0.4 kept 3-5 GB of graphics card
  libraries there. The \\?\ prefix also removes over-long paths. }
procedure RemovePython();
var Code: Integer;
begin
  if FileExists(ExpandConstant('{app}\python\libraries.txt')) then
    Exec(ExpandConstant('{cmd}'), '/C rd /s /q "\\?\' + ExpandConstant('{app}\python') + '"', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;

procedure CurStepChanged(CurStep: TSetupStep);
begin
  if CurStep = ssInstall then RemovePython();
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
begin
  if CurUninstallStep = usUninstall then RemovePython();
end;
