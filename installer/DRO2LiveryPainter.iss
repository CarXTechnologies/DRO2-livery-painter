; DRO2 Livery Painter - Inno Setup 6 script. Built by installer/build.py (it passes the defines below).
; Setup.exe = program + embedded Python. The libraries (PyTorch, PySide6, ...) are downloaded during installation:
; the exact files listed in wheels.lock, for the variant that fits the graphics card (see build.py).
;
; Command-line switches for testing: /GPU="name;driver;compute capability" (or /GPU=none) simulates a graphics card,
; /VARIANT=cu130|cu126|cpu forces the library variant, /WHEELS=<folder> takes the .whl files from a folder
; instead of downloading them, /DETECTONLY=<file> writes the graphics card verdict to a file and exits,
; /NOSHORTCUTS installs without Start menu / desktop shortcuts.

#ifndef AppVersion
  #define AppVersion "0.0.0"
#endif
#ifndef StageDir
  #define StageDir "..\build\stage"
#endif
#ifndef OutDir
  #define OutDir "..\build\out"
#endif
#ifndef LockFile
  #define LockFile "wheels.lock"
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
; the libraries need ~5 GB on disk (shown on the folder page); the real check happens before the download
ExtraDiskSpaceRequired=5000000000
CloseApplications=yes

[Languages]
Name: "english"; MessagesFile: "compiler:Default.isl"
Name: "russian"; MessagesFile: "compiler:Languages\Russian.isl"

[CustomMessages]
english.GpuTitle=Graphics card check
english.GpuSub=The program generates liveries on an NVIDIA graphics card.
english.GpuOk=Found: %1 (driver %2).%n%nEverything is fine: generation will run on the graphics card.
english.GpuOldCard=Found: %1 (driver %2).%n%nThis card is supported, but needs a larger version of the libraries.
english.GpuOldDriver=Found: %1, but the NVIDIA driver is old (%2).%n%nThe program will work with a compatible (larger) version of the libraries. For the best result update the driver to version 580 or newer: nvidia.com/drivers or the NVIDIA App.
english.GpuNoDriver=Found: %1, but the NVIDIA driver is missing or too old.%n%nUpdate the driver (nvidia.com/drivers or the NVIDIA App), otherwise the program works on the processor (with its own fast engine). You can install now and update the driver later.
english.GpuTooOld=Found: %1 - this graphics card is too old for the program.%n%nThe program will work on the processor: generation is many times slower (it can take hours).
english.GpuNone=No NVIDIA graphics card found.%n%nThe program will work on the processor with its own fast engine: a sticker takes from half a minute to a few minutes.
english.GpuDownload=During installation about %1 GB will be downloaded (libraries for this graphics card). Internet connection is required.
english.GpuReuse=The libraries are already installed - nothing will be downloaded.
english.DiskSpace=Not enough free disk space on %1: about %2 GB is needed for the download and the libraries, %3 GB is free.
english.DownloadFailed=Download failed:%n%n%1%n%nCheck the internet connection. Try again?
english.InstallingLibs=Installing the libraries (PyTorch, PySide6) - this can take a few minutes...
english.LibsFailed=The libraries could not be installed (code %1). Details: %2%n%nRun the installer again. If it fails again, send this file to the developers.
english.DesktopIcon=Create a desktop shortcut
english.RunApp=Start DRO2 Livery Painter
english.PathTooLong=The folder path is too long (%1 characters). The libraries have very long file names - choose a folder with a path of up to %2 characters, for example the suggested one.

russian.GpuTitle=Проверка видеокарты
russian.GpuSub=Программа создает ливреи на видеокарте NVIDIA.
russian.GpuOk=Найдена видеокарта: %1 (драйвер %2).%n%nВсе в порядке: генерация пойдет на видеокарте.
russian.GpuOldCard=Найдена видеокарта: %1 (драйвер %2).%n%nОна поддерживается, но для нее нужна более крупная версия библиотек.
russian.GpuOldDriver=Найдена видеокарта: %1, но драйвер NVIDIA устарел (%2).%n%nПрограмма будет работать с совместимой (более крупной) версией библиотек. Для лучшего результата обновите драйвер до версии 580 или новее: nvidia.ru/drivers или приложение NVIDIA App.
russian.GpuNoDriver=Найдена видеокарта: %1, но драйвер NVIDIA не установлен или слишком старый.%n%nОбновите драйвер (nvidia.ru/drivers или приложение NVIDIA App), иначе программа будет работать на процессоре (на собственном быстром движке). Можно установить сейчас, а драйвер обновить потом.
russian.GpuTooOld=Найдена видеокарта: %1 - она слишком старая для программы.%n%nПрограмма будет работать на процессоре: генерация во много раз медленнее (может идти часами).
russian.GpuNone=Видеокарта NVIDIA не найдена.%n%nПрограмма будет работать на процессоре на собственном быстром движке: стикер занимает от полуминуты до нескольких минут.
russian.GpuDownload=Во время установки будет скачано около %1 ГБ (библиотеки для этой видеокарты). Нужен интернет.
russian.GpuReuse=Библиотеки уже установлены - ничего скачивать не нужно.
russian.DiskSpace=Не хватает места на диске %1: для загрузки и библиотек нужно около %2 ГБ, свободно %3 ГБ.
russian.DownloadFailed=Не удалось скачать:%n%n%1%n%nПроверьте подключение к интернету. Попробовать еще раз?
russian.InstallingLibs=Установка библиотек (PyTorch, PySide6) - это может занять несколько минут...
russian.LibsFailed=Не удалось установить библиотеки (код %1). Подробности: %2%n%nЗапустите установщик еще раз. Если не поможет - отправьте этот файл разработчикам.
russian.DesktopIcon=Создать ярлык на рабочем столе
russian.RunApp=Запустить DRO2 Livery Painter
russian.PathTooLong=Слишком длинный путь к папке (%1 символов). У файлов библиотек очень длинные имена - выберите папку с путем до %2 символов, например предложенную.

[Tasks]
Name: "desktopicon"; Description: "{cm:DesktopIcon}"

[Files]
Source: "{#StageDir}\*"; DestDir: "{app}"; Flags: ignoreversion recursesubdirs createallsubdirs
Source: "{#LockFile}"; DestDir: "{app}\python"; DestName: "wheels.lock"; Flags: ignoreversion

[Icons]
Name: "{autoprograms}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\livery_app.py"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\icons\app.ico"; AppUserModelID: "CarX.DRO2LiveryPainter"; Check: WantShortcuts
Name: "{autodesktop}\{#AppName}"; Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\livery_app.py"""; WorkingDir: "{app}"; IconFilename: "{app}\assets\icons\app.ico"; AppUserModelID: "CarX.DRO2LiveryPainter"; Tasks: desktopicon; Check: WantShortcuts

[Run]
Filename: "{app}\python\pythonw.exe"; Parameters: """{app}\livery_app.py"""; WorkingDir: "{app}"; Description: "{cm:RunApp}"; Flags: nowait postinstall skipifsilent

[InstallDelete]
; a new version brings its own program files; the libraries (python\Lib) are kept when they match
Type: filesandordirs; Name: "{app}\__pycache__"

[UninstallDelete]
Type: filesandordirs; Name: "{app}\python"
Type: filesandordirs; Name: "{app}\__pycache__"
Type: files; Name: "{app}\install_log.txt"
Type: filesandordirs; Name: "{localappdata}\{#AppName}\temp"

[Code]
var
  GpuPage: TOutputMsgWizardPage;
  DownloadPage: TDownloadWizardPage;
  Variant, GpuText, LockId, WheelDir: String;
  LockLines: TArrayOfString;
  SkipLibs: Boolean;

function DecSep(): String;
begin
  if ActiveLanguage = 'russian' then Result := ',' else Result := '.';
end;

{ bytes -> "2,1" (GB with one decimal) }
function GB(Bytes: Int64): String;
var T: Int64;
begin
  T := (Bytes + 50000000) div 100000000;
  Result := IntToStr(T div 10) + DecSep + IntToStr(T mod 10);
end;

function Field(S: String; N: Integer; Sep: String): String;
var P: Integer;
begin
  while N > 0 do
  begin
    P := Pos(Sep, S);
    if P = 0 then begin Result := ''; Exit; end;
    S := Copy(S, P + Length(Sep), Length(S));
    N := N - 1;
  end;
  P := Pos(Sep, S);
  if P > 0 then S := Copy(S, 1, P - 1);
  Result := Trim(S);
end;

{ "12.0" -> 120, "580.97" -> 580 }
function Ver10(S: String): Integer;
var P: Integer;
begin
  P := Pos('.', S);
  if P = 0 then Result := StrToIntDef(S, 0) * 10
  else Result := StrToIntDef(Copy(S, 1, P - 1), 0) * 10 + StrToIntDef(Copy(S, P + 1, 1), 0);
end;

function Major(S: String): Integer;
var P: Integer;
begin
  P := Pos('.', S);
  if P > 0 then S := Copy(S, 1, P - 1);
  Result := StrToIntDef(S, 0);
end;

{ nvidia-smi query -> lines "name, driver[, compute capability]" }
function RunSmi(Fields: String; var Lines: TArrayOfString): Boolean;
var Smi, OutF: String; Code: Integer;
begin
  Result := False;
  Smi := ExpandConstant('{sys}\nvidia-smi.exe');
  if not FileExists(Smi) then Exit;
  OutF := ExpandConstant('{tmp}\gpu.txt');
  DeleteFile(OutF);
  if Exec(ExpandConstant('{cmd}'), '/C ""' + Smi + '" --query-gpu=' + Fields + ' --format=csv,noheader > "' + OutF + '" 2>&1"',
          '', SW_HIDE, ewWaitUntilTerminated, Code) and (Code = 0) then
    Result := LoadStringsFromFile(OutF, Lines) and (GetArrayLength(Lines) > 0);
end;

{ name of an NVIDIA adapter known to Windows (works without nvidia-smi) }
function WmiNvidiaName(): String;
var Locator, Service, Items, Item: Variant; I: Integer; N: String;
begin
  Result := '';
  try
    Locator := CreateOleObject('WbemScripting.SWbemLocator');
    Service := Locator.ConnectServer('.', 'root\CIMV2');
    Items := Service.ExecQuery('SELECT Name FROM Win32_VideoController');
    for I := 0 to Items.Count - 1 do
    begin
      Item := Items.ItemIndex(I);
      N := Item.Name;
      if Pos('NVIDIA', Uppercase(N)) > 0 then begin Result := N; Exit; end;
    end;
  except
  end;
end;

{ choose the library variant: cu130 / cu126 / cpu, and the text for the check page }
procedure DetectGpu();
var Lines: TArrayOfString; Sim, Name, Drv, Cc, BestName, BestDrv: String; I, BestCc, C: Integer; HasCc: Boolean;
begin
  Sim := ExpandConstant('{param:GPU|}');
  BestCc := -1; BestName := ''; BestDrv := ''; HasCc := True;
  if Sim <> '' then
  begin
    if Lowercase(Sim) <> 'none' then
    begin
      BestName := Field(Sim, 0, ';'); BestDrv := Field(Sim, 1, ';'); Cc := Field(Sim, 2, ';');
      if Cc = '' then HasCc := False else BestCc := Ver10(Cc);
    end;
  end
  else if RunSmi('name,driver_version,compute_cap', Lines) and (Pos('not a valid field', Lines[0]) = 0) then
  begin
    for I := 0 to GetArrayLength(Lines) - 1 do
    begin
      Name := Field(Lines[I], 0, ','); Drv := Field(Lines[I], 1, ','); Cc := Field(Lines[I], 2, ',');
      C := Ver10(Cc);
      if (Name <> '') and (C > BestCc) then begin BestCc := C; BestName := Name; BestDrv := Drv; end;
    end;
  end
  else if RunSmi('name,driver_version', Lines) then
  begin
    { driver too old to report the compute capability }
    BestName := Field(Lines[0], 0, ','); BestDrv := Field(Lines[0], 1, ','); HasCc := False;
  end
  else
    BestName := WmiNvidiaName();

  if BestName = '' then
  begin
    Variant := 'cpu'; GpuText := CustomMessage('GpuNone');
  end
  else if (BestDrv = '') or (Major(BestDrv) < 528) then
  begin
    { driver missing / very old: install the compatible libraries, they start working after a driver update }
    Variant := 'cu126'; GpuText := FmtMessage(CustomMessage('GpuNoDriver'), [BestName]);
  end
  else if HasCc and (BestCc < 50) then
  begin
    Variant := 'cpu'; GpuText := FmtMessage(CustomMessage('GpuTooOld'), [BestName]);
  end
  else if not HasCc or (BestCc < 75) then
  begin
    Variant := 'cu126'; GpuText := FmtMessage(CustomMessage('GpuOldCard'), [BestName, BestDrv]);
  end
  else if Major(BestDrv) < 580 then
  begin
    Variant := 'cu126'; GpuText := FmtMessage(CustomMessage('GpuOldDriver'), [BestName, BestDrv]);
  end
  else
  begin
    Variant := 'cu130'; GpuText := FmtMessage(CustomMessage('GpuOk'), [BestName, BestDrv]);
  end;
  if ExpandConstant('{param:VARIANT|}') <> '' then
    Variant := ExpandConstant('{param:VARIANT|}');
end;

function LineFor(I: Integer): Boolean;
var V: String;
begin
  V := Field(LockLines[I], 0, '|');
  Result := (Copy(LockLines[I], 1, 1) <> '#') and (Trim(LockLines[I]) <> '') and ((V = 'all') or (V = Variant));
end;

function DownloadBytes(): Int64;
var I: Integer;
begin
  Result := 0;
  for I := 0 to GetArrayLength(LockLines) - 1 do
    if LineFor(I) then Result := Result + StrToInt64Def(Field(LockLines[I], 4, '|'), 0);
end;

{ libraries already installed with the same lock and variant (update / reinstall) -> no download }
function LibsInstalled(): Boolean;
var M: TArrayOfString;
begin
  Result := LoadStringsFromFile(AddBackslash(WizardDirValue) + 'python\libraries.txt', M) and (GetArrayLength(M) > 0)
            and (Trim(M[0]) = Variant + '|' + LockId);
end;

function WantShortcuts(): Boolean;
begin
  Result := ExpandConstant('{param:NOSHORTCUTS|x}') = 'x';
end;

function OnDownloadProgress(const Url, FileName: String; const Progress, ProgressMax: Int64): Boolean;
begin
  Result := True;
end;

function InitializeSetup(): Boolean;
var Report: String;
begin
  Result := True;
  ExtractTemporaryFile('wheels.lock');
  LoadStringsFromFile(ExpandConstant('{tmp}\wheels.lock'), LockLines);
  LockId := Copy(GetSHA256OfFile(ExpandConstant('{tmp}\wheels.lock')), 1, 16);
  DetectGpu();
  Log('Graphics card: ' + Variant + ' - ' + GpuText);
  Report := ExpandConstant('{param:DETECTONLY|}');
  if Report <> '' then
  begin
    SaveStringToFile(Report, Variant + ' | ' + GB(DownloadBytes()) + ' GB | ' + GpuText + #13#10, True);
    Result := False;
  end;
end;

procedure InitializeWizard();
begin
  GpuPage := CreateOutputMsgPage(wpWelcome, CustomMessage('GpuTitle'), CustomMessage('GpuSub'), GpuText);
  DownloadPage := CreateDownloadPage(SetupMessage(msgWizardPreparing), SetupMessage(msgPreparingDesc), @OnDownloadProgress);
end;

procedure CurPageChanged(CurPageID: Integer);
begin
  if CurPageID = GpuPage.ID then
    GpuPage.MsgLabel.Caption := GpuText + #13#10#13#10 + FmtMessage(CustomMessage('GpuDownload'), [GB(DownloadBytes())]);
end;

function EnoughSpace(): Boolean;
var Free, Total, Need: Int64; Drive: String;
begin
  Result := True;
  Need := DownloadBytes() * 3 + 300000000;      { download + unpacked libraries }
  Drive := ExtractFileDrive(WizardDirValue);
  if GetSpaceOnDisk64(Drive, Free, Total) and (Free < Need) then
  begin
    SuppressibleMsgBox(FmtMessage(CustomMessage('DiskSpace'), [Drive, GB(Need), GB(Free)]), mbError, MB_OK, IDOK);
    Result := False;
  end;
end;

function DownloadLibs(): Boolean;
var I: Integer;
begin
  Result := False;
  repeat
    DownloadPage.Clear;
    for I := 0 to GetArrayLength(LockLines) - 1 do
      if LineFor(I) then
        DownloadPage.Add(Field(LockLines[I], 2, '|'), Field(LockLines[I], 1, '|'), Field(LockLines[I], 3, '|'));
    DownloadPage.Show;
    try
      try
        DownloadPage.Download;
        Result := True;
      except
        if DownloadPage.AbortedByUser then Exit;
        if SuppressibleMsgBox(FmtMessage(CustomMessage('DownloadFailed'), [GetExceptionMessage]), mbError, MB_YESNO, IDNO) <> IDYES then Exit;
      end;
    finally
      DownloadPage.Hide;
    end;
  until Result;
end;

function NextButtonClick(CurPageID: Integer): Boolean;
begin
  Result := True;
  { library files have paths up to ~150 characters inside the program folder; Windows limit is 260 }
  if (CurPageID = wpSelectDir) and (Length(WizardDirValue) > 100) then
  begin
    SuppressibleMsgBox(FmtMessage(CustomMessage('PathTooLong'), [IntToStr(Length(WizardDirValue)), '100']), mbError, MB_OK, IDOK);
    Result := False;
    Exit;
  end;
  if CurPageID = wpReady then
  begin
    WheelDir := ExpandConstant('{param:WHEELS|}');
    SkipLibs := LibsInstalled();
    if SkipLibs or (WheelDir <> '') then Exit;
    Result := EnoughSpace() and DownloadLibs();
    WheelDir := ExpandConstant('{tmp}');
  end;
end;

function UpdateReadyMemo(Space, NewLine, MemoUserInfoInfo, MemoDirInfo, MemoTypeInfo, MemoComponentsInfo,
  MemoGroupInfo, MemoTasksInfo: String): String;
var S: String;
begin
  S := MemoDirInfo;
  if MemoTasksInfo <> '' then S := S + NewLine + NewLine + MemoTasksInfo;
  if LibsInstalled() then
    S := S + NewLine + NewLine + CustomMessage('GpuReuse')
  else
    S := S + NewLine + NewLine + FmtMessage(CustomMessage('GpuDownload'), [GB(DownloadBytes())]);
  Result := S;
end;

procedure CurStepChanged(CurStep: TSetupStep);
var Code: Integer; LogF, Params: String;
begin
  if (CurStep = ssPostInstall) and not SkipLibs then
  begin
    WizardForm.StatusLabel.Caption := CustomMessage('InstallingLibs');
    WizardForm.FilenameLabel.Caption := '';
    WizardForm.ProgressGauge.Style := npbstMarquee;
    LogF := ExpandConstant('{app}\install_log.txt');
    Params := '"' + ExpandConstant('{app}\setup_deps.py') + '" --wheels "' + RemoveBackslashUnlessRoot(WheelDir) +
              '" --variant ' + Variant + ' --lock-id ' + LockId + ' --log "' + LogF + '"';
    if not Exec(ExpandConstant('{app}\python\python.exe'), Params, ExpandConstant('{app}'), SW_HIDE, ewWaitUntilTerminated, Code) then
      Code := -1;
    WizardForm.ProgressGauge.Style := npbstNormal;
    if Code <> 0 then
      SuppressibleMsgBox(FmtMessage(CustomMessage('LibsFailed'), [IntToStr(Code), LogF]), mbError, MB_OK, IDOK);
  end;
end;

procedure CurUninstallStepChanged(CurUninstallStep: TUninstallStep);
var Code: Integer;
begin
  { the libraries installed by pip are not tracked by the uninstaller; the \\?\ prefix also removes over-long paths }
  if CurUninstallStep = usUninstall then
    Exec(ExpandConstant('{cmd}'), '/C rd /s /q "\\?\' +ExpandConstant('{app}\python\Lib') + '"', '', SW_HIDE, ewWaitUntilTerminated, Code);
end;
