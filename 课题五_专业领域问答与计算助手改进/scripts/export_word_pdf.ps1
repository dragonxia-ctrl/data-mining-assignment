param(
    [Parameter(Mandatory=$true)][string]$InputFile,
    [Parameter(Mandatory=$true)][string]$OutputPdf
)

$ErrorActionPreference = "Stop"
$word = New-Object -ComObject Word.Application
$word.Visible = $false
$word.DisplayAlerts = 0
try {
    $doc = $word.Documents.Open($InputFile, $false, $false)
    # 更新目录与页码域
    try { $doc.Fields.Update() | Out-Null } catch {}
    foreach ($toc in $doc.TablesOfContents) { $toc.Update() | Out-Null }
    try { $doc.Repaginate() } catch {}
    $doc.Save()
    $doc.ExportAsFixedFormat($OutputPdf, 17, $false, 0, 0, 0, 0, 0, $true, $true, 1, $true, $true, $false)
    $doc.Close($false)
    Write-Output "PDF: $OutputPdf"
} finally {
    $word.Quit()
    [System.Runtime.InteropServices.Marshal]::ReleaseComObject($word) | Out-Null
}
