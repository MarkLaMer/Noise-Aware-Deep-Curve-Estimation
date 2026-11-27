# Builds dist\NA-DCE.exe (single file, no console) from app\nadce_app.py and the ONNX models in app\models.
# Export models first, e.g.:  python scripts\export_onnx.py --ckpt outputs\final\full_s1\last.pth --out app\models\nadce.onnx
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
& $py -m PyInstaller --noconfirm --clean --onefile --windowed --name "NA-DCE" `
    --icon app\icon.ico `
    --add-data "app\models;models" `
    --add-data "app\icon.ico;." `
    --exclude-module torch --exclude-module torchvision --exclude-module matplotlib `
    --exclude-module scipy --exclude-module skimage --exclude-module lpips `
    app\nadce_app.py
Get-Item dist\NA-DCE.exe | Select-Object Name, @{n="MB";e={[math]::Round($_.Length / 1MB, 1)}}
