param([string]$ExecutableName='ModelSandbox.exe')
$ErrorActionPreference='Stop'
if($ExecutableName -notmatch '^ModelSandbox(?:\.next)?\.exe$'){throw '无效的输出文件名'}
$project=(Resolve-Path (Join-Path $PSScriptRoot '..')).Path
$release=Join-Path $project 'release/ModelSandbox'
$app=Join-Path $release 'app'
New-Item -ItemType Directory -Force $app | Out-Null
foreach($name in 'sandbox','vendor','apps/web/dist','benchmark-data','cloud','licenses/web'){
    $src=Join-Path $project $name
    $dest=Join-Path $app $name
    robocopy $src $dest /E /XD __pycache__ /XF *.pyc /NFL /NDL /NJH /NJS /NP | Out-Null
    if($LASTEXITCODE -ge 8){throw "复制 $name 失败"}
}
foreach($name in 'compression_worker.py','inspect_worker.py'){Copy-Item -LiteralPath (Join-Path $project $name) -Destination $app -Force}
Copy-Item -LiteralPath (Join-Path $PSScriptRoot 'mcp_stdio.py') -Destination $app -Force
Copy-Item -LiteralPath (Join-Path $PSScriptRoot '桌面版使用说明.md') -Destination $release -Force
Copy-Item -LiteralPath (Join-Path $project '../fixed_tokenizer.py') -Destination $app -Force
$demo=Join-Path $app 'examples';New-Item -ItemType Directory -Force $demo|Out-Null
Copy-Item -LiteralPath (Join-Path $project 'examples/base-replay.zip') -Destination $demo -Force
$sdk=Join-Path $project '.build-input/webview2'
$notices=Join-Path $release 'licenses/WebView2';New-Item -ItemType Directory -Force $notices|Out-Null
foreach($name in 'LICENSE.txt','NOTICE.txt'){Copy-Item -LiteralPath (Join-Path $sdk $name) -Destination $notices -Force}
foreach($rel in 'lib/net462/Microsoft.Web.WebView2.WinForms.dll','lib/net462/Microsoft.Web.WebView2.Core.dll','runtimes/win-x64/native/WebView2Loader.dll'){
    $sourceDll=Join-Path $sdk $rel
    $targetDll=Join-Path $release (Split-Path $rel -Leaf)
    if((Test-Path -LiteralPath $targetDll) -and (Get-FileHash -LiteralPath $sourceDll).Hash -eq (Get-FileHash -LiteralPath $targetDll).Hash){continue}
    Copy-Item -LiteralPath $sourceDll -Destination $targetDll -Force
}
$csc=Join-Path $env:WINDIR 'Microsoft.NET/Framework64/v4.0.30319/csc.exe'
& $csc /nologo /target:winexe /platform:x64 /optimize+ "/out:$release/$ExecutableName" /r:System.Windows.Forms.dll /r:System.Drawing.dll /r:System.Web.Extensions.dll "/r:$release/Microsoft.Web.WebView2.WinForms.dll" "/r:$release/Microsoft.Web.WebView2.Core.dll" (Join-Path $PSScriptRoot 'ModelSandbox.cs')
if($LASTEXITCODE){throw "桌面程序编译失败"}
$cloudPackage=Join-Path (Split-Path $release -Parent) 'ModelSandbox-Cloud.zip'
$builder=Join-Path $project '.venv/Scripts/python.exe'
& $builder -B (Join-Path $app 'sandbox/cloud_bundle.py') $cloudPackage
if($LASTEXITCODE){throw "云运行包构建失败"}
foreach($webRoot in (Join-Path $app 'apps/web/dist'),(Join-Path $project 'apps/web/dist')){
    $downloads=Join-Path $webRoot 'cloud'
    New-Item -ItemType Directory -Force $downloads | Out-Null
    Copy-Item -LiteralPath $cloudPackage,(Join-Path $app 'cloud/ModelSandbox-Colab.ipynb') -Destination $downloads -Force
}
