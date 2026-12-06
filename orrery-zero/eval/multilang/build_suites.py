"""Generate powershell_suite.jsonl and bash_suite.jsonl (100 original tasks each, MultiPL-E shaped).

Row fields: name, language ("ps1"/"sh"), prompt (doc comment + function header, ends with newline),
tests (closing brace + assertions; non-zero exit on failure), stop_tokens, canonical (reference body).
Assembly rule (same as MultiPL-E): program = prompt + completion + "\\n" + tests.

Run ``python build_suites.py`` to regenerate the two JSONL files next to this script.  The tasks are
hand-written for this project and are not copied from any benchmark.
"""
from __future__ import annotations

import json
from pathlib import Path

HERE = Path(__file__).resolve().parent

# -cne: string comparison must be ordinal and case-sensitive (plain -ne ignores case, so an unchanged input would pass).
PS_HELPER = r"""
function Assert-Equal {
    param($Actual, $Expected)
    if ("$Actual" -cne "$Expected") {
        [Console]::Error.WriteLine("FAIL: expected [$Expected] got [$Actual]")
        exit 1
    }
}
"""

# (name, doc lines, function header lines, canonical body, test lines)
PS_TASKS = [
("Reverse-String",
 ["Return the text with its characters in reverse order.", "Reverse-String 'abc'  -> 'cba'"],
 "function Reverse-String {\n    param([string]$Text)",
 r"""    $chars = $Text.ToCharArray()
    [array]::Reverse($chars)
    -join $chars""",
 ["Assert-Equal (Reverse-String 'abc') 'cba'", "Assert-Equal (Reverse-String 'racecar!') '!racecar'",
  "Assert-Equal (Reverse-String '') ''"]),

("Get-VowelCount",
 ["Count the vowels (a, e, i, o, u, any case) in the text.", "Get-VowelCount 'Hello World' -> 3"],
 "function Get-VowelCount {\n    param([string]$Text)",
 r"""    ([regex]::Matches($Text, '[aeiou]', 'IgnoreCase')).Count""",
 ["Assert-Equal (Get-VowelCount 'Hello World') 3", "Assert-Equal (Get-VowelCount 'rhythm') 0",
  "Assert-Equal (Get-VowelCount 'AEIOUaeiou') 10"]),

("Test-Palindrome",
 ["Return $true when the text reads the same forwards and backwards, ignoring case and any",
  "character that is not a letter or digit.", "Test-Palindrome 'A man, a plan, a canal: Panama' -> True"],
 "function Test-Palindrome {\n    param([string]$Text)",
 r"""    $clean = ($Text.ToLower() -replace '[^a-z0-9]', '')
    $chars = $clean.ToCharArray()
    [array]::Reverse($chars)
    return ($clean -eq (-join $chars))""",
 ["Assert-Equal (Test-Palindrome 'A man, a plan, a canal: Panama') 'True'",
  "Assert-Equal (Test-Palindrome 'hello') 'False'", "Assert-Equal (Test-Palindrome 'No lemon, no melon') 'True'"]),

("Get-EvenSum",
 ["Return the sum of the even numbers in the array (0 when there are none).", "Get-EvenSum @(1,2,3,4) -> 6"],
 "function Get-EvenSum {\n    param([int[]]$Numbers)",
 r"""    $m = $Numbers | Where-Object { $_ % 2 -eq 0 } | Measure-Object -Sum
    [int]$m.Sum""",
 ["Assert-Equal (Get-EvenSum @(1,2,3,4)) 6", "Assert-Equal (Get-EvenSum @(1,3,5)) 0",
  "Assert-Equal (Get-EvenSum @(10,-2,7)) 8"]),

("Get-Fibonacci",
 ["Return the first Count Fibonacci numbers starting 0, 1 (Count >= 1).", "Get-Fibonacci 5 -> 0 1 1 2 3"],
 "function Get-Fibonacci {\n    param([int]$Count)",
 r"""    $a = 0; $b = 1
    $out = @()
    for ($i = 0; $i -lt $Count; $i++) {
        $out += $a
        $a, $b = $b, ($a + $b)
    }
    $out""",
 ["Assert-Equal (Get-Fibonacci 5) '0 1 1 2 3'", "Assert-Equal (Get-Fibonacci 1) '0'",
  "Assert-Equal (Get-Fibonacci 10) '0 1 1 2 3 5 8 13 21 34'"]),

("Get-Factorial",
 ["Return N! as an integer (N >= 0).", "Get-Factorial 5 -> 120"],
 "function Get-Factorial {\n    param([int]$N)",
 r"""    [long]$r = 1
    for ($i = 2; $i -le $N; $i++) { $r *= $i }
    $r""",
 ["Assert-Equal (Get-Factorial 0) 1", "Assert-Equal (Get-Factorial 5) 120", "Assert-Equal (Get-Factorial 15) 1307674368000"]),

("Test-Prime",
 ["Return $true if N is a prime number, otherwise $false.", "Test-Prime 7 -> True"],
 "function Test-Prime {\n    param([int]$N)",
 r"""    if ($N -lt 2) { return $false }
    for ($i = 2; $i * $i -le $N; $i++) {
        if ($N % $i -eq 0) { return $false }
    }
    return $true""",
 ["Assert-Equal (Test-Prime 7) 'True'", "Assert-Equal (Test-Prime 1) 'False'", "Assert-Equal (Test-Prime 91) 'False'",
  "Assert-Equal (Test-Prime 97) 'True'"]),

("Get-UniqueSorted",
 ["Return the distinct numbers in ascending order.", "Get-UniqueSorted @(3,1,3,2) -> 1 2 3"],
 "function Get-UniqueSorted {\n    param([int[]]$Numbers)",
 r"""    $Numbers | Sort-Object -Unique""",
 ["Assert-Equal (Get-UniqueSorted @(3,1,3,2)) '1 2 3'", "Assert-Equal (Get-UniqueSorted @(5,5,5)) '5'",
  "Assert-Equal (Get-UniqueSorted @(10,2,10,-1)) '-1 2 10'"]),

("Join-Items",
 ["Join the items with the separator and return one string.", "Join-Items @('a','b','c') '-' -> 'a-b-c'"],
 "function Join-Items {\n    param([string[]]$Items, [string]$Separator)",
 r"""    $Items -join $Separator""",
 ["Assert-Equal (Join-Items @('a','b','c') '-') 'a-b-c'", "Assert-Equal (Join-Items @('x') ', ') 'x'",
  "Assert-Equal (Join-Items @('1','2') '') '12'"]),

("Get-WordCount",
 ["Return the number of whitespace-separated words in the text.", "Get-WordCount '  the quick  fox ' -> 3"],
 "function Get-WordCount {\n    param([string]$Text)",
 r"""    @($Text -split '\s+' | Where-Object { $_ -ne '' }).Count""",
 ["Assert-Equal (Get-WordCount '  the quick  fox ') 3", "Assert-Equal (Get-WordCount '') 0",
  "Assert-Equal (Get-WordCount 'one') 1"]),

("Get-LongestWord",
 ["Return the longest whitespace-separated word; on a tie return the earliest one.",
  "Get-LongestWord 'aa bbb cc ddd' -> 'bbb'"],
 "function Get-LongestWord {\n    param([string]$Text)",
 r"""    $Text -split '\s+' | Where-Object { $_ -ne '' } | Sort-Object Length -Descending -Stable | Select-Object -First 1""",
 ["Assert-Equal (Get-LongestWord 'aa bbb cc ddd') 'bbb'", "Assert-Equal (Get-LongestWord 'a') 'a'",
  "Assert-Equal (Get-LongestWord 'xx yy') 'xx'"]),

("ConvertTo-TitleWords",
 ["Upper-case the first letter of every space-separated word and lower-case the rest.",
  "ConvertTo-TitleWords 'hELLO wORLD' -> 'Hello World'"],
 "function ConvertTo-TitleWords {\n    param([string]$Text)",
 r"""    $words = $Text -split ' ' | ForEach-Object {
        if ($_.Length -gt 0) { $_.Substring(0, 1).ToUpper() + $_.Substring(1).ToLower() } else { $_ }
    }
    $words -join ' '""",
 ["Assert-Equal (ConvertTo-TitleWords 'hELLO wORLD') 'Hello World'", "Assert-Equal (ConvertTo-TitleWords 'a') 'A'",
  "Assert-Equal (ConvertTo-TitleWords 'the end') 'The End'"]),

("Get-CharFrequency",
 ["Return the frequency of each character as 'c=count' pairs sorted by character and joined",
  "with commas (lower-case input only).", "Get-CharFrequency 'banana' -> 'a=3,b=1,n=2'"],
 "function Get-CharFrequency {\n    param([string]$Text)",
 r"""    $pairs = $Text.ToCharArray() | Group-Object -CaseSensitive | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Count)" }
    $pairs -join ','""",
 ["Assert-Equal (Get-CharFrequency 'banana') 'a=3,b=1,n=2'", "Assert-Equal (Get-CharFrequency 'zz') 'z=2'",
  "Assert-Equal (Get-CharFrequency 'abc') 'a=1,b=1,c=1'"]),

("Group-WordsByLength",
 ["Group words by length. Return 'len:word,word' groups ordered by numeric length, words sorted",
  "inside a group, groups joined with ';'.", "Group-WordsByLength @('dog','horse','cat') -> '3:cat,dog;5:horse'"],
 "function Group-WordsByLength {\n    param([string[]]$Words)",
 r"""    $groups = $Words | Group-Object Length | Sort-Object { [int]$_.Name } | ForEach-Object {
        "$($_.Name):" + (($_.Group | Sort-Object) -join ',')
    }
    $groups -join ';'""",
 ["Assert-Equal (Group-WordsByLength @('dog','horse','cat')) '3:cat,dog;5:horse'",
  "Assert-Equal (Group-WordsByLength @('a','bb','c')) '1:a,c;2:bb'",
  "Assert-Equal (Group-WordsByLength @('hello')) '5:hello'"]),

("Get-MinMax",
 ["Return 'min,max' of the numbers using Measure-Object.", "Get-MinMax @(3,9,-2,5) -> '-2,9'"],
 "function Get-MinMax {\n    param([double[]]$Numbers)",
 r"""    $m = $Numbers | Measure-Object -Minimum -Maximum
    "$($m.Minimum),$($m.Maximum)" """.rstrip(),
 ["Assert-Equal (Get-MinMax @(3,9,-2,5)) '-2,9'", "Assert-Equal (Get-MinMax @(4)) '4,4'",
  "Assert-Equal (Get-MinMax @(1.5,0.5)) '0.5,1.5'"]),

("Get-AverageRounded",
 ["Return the mean of the numbers rounded to 2 decimal places.", "Get-AverageRounded @(1,2,2) -> 1.67"],
 "function Get-AverageRounded {\n    param([double[]]$Numbers)",
 r"""    $avg = ($Numbers | Measure-Object -Average).Average
    [math]::Round($avg, 2)""",
 ["Assert-Equal (Get-AverageRounded @(1,2,2)) '1.67'", "Assert-Equal (Get-AverageRounded @(4,6)) '5'",
  "Assert-Equal (Get-AverageRounded @(0.5,0.25)) '0.38'"]),

("Select-GreaterThan",
 ["Return the numbers strictly greater than Threshold, keeping their order, using a pipeline.",
  "Select-GreaterThan @(1,5,3,8) 3 -> 5 8"],
 "function Select-GreaterThan {\n    param([int[]]$Numbers, [int]$Threshold)",
 r"""    $Numbers | Where-Object { $_ -gt $Threshold }""",
 ["Assert-Equal (Select-GreaterThan @(1,5,3,8) 3) '5 8'", "Assert-Equal (Select-GreaterThan @(1,2) 9) ''",
  "Assert-Equal (Select-GreaterThan @(-1,0,1) -1) '0 1'"]),

("Get-Squares",
 ["Return the square of each number, in order, using ForEach-Object.", "Get-Squares @(1,2,3) -> 1 4 9"],
 "function Get-Squares {\n    param([int[]]$Numbers)",
 r"""    $Numbers | ForEach-Object { $_ * $_ }""",
 ["Assert-Equal (Get-Squares @(1,2,3)) '1 4 9'", "Assert-Equal (Get-Squares @(-4)) '16'",
  "Assert-Equal (Get-Squares @(0,10)) '0 100'"]),

("New-NumberedFiles",
 ["Create directory Dir (if needed) and in it the files file1.txt .. fileN.txt (N = Count >= 1),",
  "each containing one line. Return the number of files now in Dir (use Get-ChildItem)."],
 "function New-NumberedFiles {\n    param([string]$Dir, [int]$Count)",
 r"""    New-Item -ItemType Directory -Force -Path $Dir | Out-Null
    1..$Count | ForEach-Object { Set-Content -Path (Join-Path $Dir "file$_.txt") -Value "line $_" }
    @(Get-ChildItem -Path $Dir -File).Count""",
 ["$d = Join-Path $PWD 'nf1'", "Assert-Equal (New-NumberedFiles $d 4) 4",
  "Assert-Equal (Test-Path (Join-Path $d 'file3.txt')) 'True'",
  "Assert-Equal (Get-Content (Join-Path $d 'file2.txt')) 'line 2'",
  "Assert-Equal (New-NumberedFiles (Join-Path $PWD 'nf2') 1) 1"]),

("Get-TotalLineCount",
 ["Return the total number of lines across all *.txt files directly inside Dir."],
 "function Get-TotalLineCount {\n    param([string]$Dir)",
 r"""    $n = 0
    Get-ChildItem -Path $Dir -File | Where-Object { $_.Extension -eq '.txt' } | ForEach-Object {
        $n += @(Get-Content -Path $_.FullName).Count
    }
    $n""",
 ["$d = Join-Path $PWD 'tl'", "New-Item -ItemType Directory -Path $d | Out-Null",
  "Set-Content -Path (Join-Path $d 'a.txt') -Value @('1','2','3')",
  "Set-Content -Path (Join-Path $d 'b.txt') -Value @('x','y')",
  "Set-Content -Path (Join-Path $d 'c.md') -Value @('ignored','ignored')",
  "Assert-Equal (Get-TotalLineCount $d) 5"]),

("Rename-Extension",
 ["Rename every file in Dir whose extension is From (without dot) so it has extension To.",
  "Return the names of all files in Dir after renaming, sorted, joined with ','."],
 "function Rename-Extension {\n    param([string]$Dir, [string]$From, [string]$To)",
 r"""    Get-ChildItem -Path $Dir -File | Where-Object { $_.Extension -eq ".$From" } | ForEach-Object {
        Rename-Item -Path $_.FullName -NewName ([IO.Path]::ChangeExtension($_.Name, $To))
    }
    (Get-ChildItem -Path $Dir -File | ForEach-Object { $_.Name } | Sort-Object) -join ','""",
 ["$d = Join-Path $PWD 're'", "New-Item -ItemType Directory -Path $d | Out-Null",
  "foreach ($n in 'a.txt','b.txt','c.log') { Set-Content -Path (Join-Path $d $n) -Value 'x' }",
  "Assert-Equal (Rename-Extension $d 'txt' 'md') 'a.md,b.md,c.log'",
  "Assert-Equal (Test-Path (Join-Path $d 'a.txt')) 'False'"]),

("Get-LargestFile",
 ["Return the name of the largest file (by Length) directly inside Dir."],
 "function Get-LargestFile {\n    param([string]$Dir)",
 r"""    (Get-ChildItem -Path $Dir -File | Sort-Object Length -Descending | Select-Object -First 1).Name""",
 ["$d = Join-Path $PWD 'lf'", "New-Item -ItemType Directory -Path $d | Out-Null",
  "Set-Content -Path (Join-Path $d 'small.txt') -Value 'a'",
  "Set-Content -Path (Join-Path $d 'big.txt') -Value ('b' * 500)",
  "Set-Content -Path (Join-Path $d 'mid.txt') -Value ('c' * 50)",
  "Assert-Equal (Get-LargestFile $d) 'big.txt'"]),

("Save-AndCountLines",
 ["Write the lines to the file Path (Set-Content), read the file back and return its line count."],
 "function Save-AndCountLines {\n    param([string]$Path, [string[]]$Lines)",
 r"""    Set-Content -Path $Path -Value $Lines
    @(Get-Content -Path $Path).Count""",
 ["Assert-Equal (Save-AndCountLines (Join-Path $PWD 's1.txt') @('a','b','c')) 3",
  "Assert-Equal (Save-AndCountLines (Join-Path $PWD 's2.txt') @('only')) 1"]),

("Add-LineAndGetLast",
 ["Append Line to the existing file Path (Add-Content) and return the last line of the file."],
 "function Add-LineAndGetLast {\n    param([string]$Path, [string]$Line)",
 r"""    Add-Content -Path $Path -Value $Line
    Get-Content -Path $Path -Tail 1""",
 ["$p = Join-Path $PWD 'log.txt'", "Set-Content -Path $p -Value 'first'",
  "Assert-Equal (Add-LineAndGetLast $p 'second') 'second'",
  "Assert-Equal (@(Get-Content $p).Count) 2",
  "Assert-Equal (Add-LineAndGetLast $p 'third') 'third'"]),

("Get-ExtensionCounts",
 ["Count the files directly inside Dir by extension (without dot). Return 'ext=count' pairs sorted by",
  "extension and joined with ','.", "-> 'md=2,txt=3'"],
 "function Get-ExtensionCounts {\n    param([string]$Dir)",
 r"""    $pairs = Get-ChildItem -Path $Dir -File | Group-Object { $_.Extension.TrimStart('.') } | Sort-Object Name | ForEach-Object { "$($_.Name)=$($_.Count)" }
    $pairs -join ','""",
 ["$d = Join-Path $PWD 'ec'", "New-Item -ItemType Directory -Path $d | Out-Null",
  "foreach ($n in 'a.txt','b.txt','c.txt','d.md','e.md') { Set-Content -Path (Join-Path $d $n) -Value 'x' }",
  "Assert-Equal (Get-ExtensionCounts $d) 'md=2,txt=3'"]),

("Get-CsvQuantityTotal",
 ["Csv is CSV text with a header row containing a 'qty' column. Return the sum of qty as an integer",
  "(use ConvertFrom-Csv)."],
 "function Get-CsvQuantityTotal {\n    param([string]$Csv)",
 r"""    $rows = ($Csv -split "\r?\n") | ConvertFrom-Csv
    [int](($rows | Measure-Object -Property qty -Sum).Sum)""",
 ["$csv = @'\nname,qty\napple,3\npear,4\nfig,10\n'@", "Assert-Equal (Get-CsvQuantityTotal $csv) 17",
  "Assert-Equal (Get-CsvQuantityTotal \"id,qty\\n1,5\") 5".replace("\\n", "`n")]),

("Get-DepartmentMembers",
 ["Csv has columns name,dept. Return the names of people in dept Dept, sorted, joined with ','."],
 "function Get-DepartmentMembers {\n    param([string]$Csv, [string]$Dept)",
 r"""    $rows = ($Csv -split "\r?\n") | ConvertFrom-Csv
    ($rows | Where-Object { $_.dept -eq $Dept } | Select-Object -ExpandProperty name | Sort-Object) -join ','""",
 ["$csv = @'\nname,dept\nzed,ops\namy,dev\nbob,ops\ncat,dev\n'@",
  "Assert-Equal (Get-DepartmentMembers $csv 'ops') 'bob,zed'",
  "Assert-Equal (Get-DepartmentMembers $csv 'dev') 'amy,cat'",
  "Assert-Equal (Get-DepartmentMembers $csv 'hr') ''"]),

("Get-JsonUserName",
 ["Json is a JSON document like {\"user\":{\"name\":\"Ann\"}}. Return the value of user.name",
  "(use ConvertFrom-Json)."],
 "function Get-JsonUserName {\n    param([string]$Json)",
 r"""    ($Json | ConvertFrom-Json).user.name""",
 ["Assert-Equal (Get-JsonUserName '{\"user\":{\"name\":\"Ann\",\"age\":3}}') 'Ann'",
  "Assert-Equal (Get-JsonUserName '{\"id\":1,\"user\":{\"name\":\"Bo Li\"}}') 'Bo Li'"]),

("Get-JsonPriceTotal",
 ["Json is an array of objects that each have a numeric 'price'. Return the sum of the prices."],
 "function Get-JsonPriceTotal {\n    param([string]$Json)",
 r"""    $items = $Json | ConvertFrom-Json
    [double](($items | Measure-Object -Property price -Sum).Sum)""",
 ["Assert-Equal (Get-JsonPriceTotal '[{\"price\":1.5},{\"price\":2},{\"price\":0.25}]') '3.75'",
  "Assert-Equal (Get-JsonPriceTotal '[{\"price\":10,\"n\":\"a\"}]') '10'"]),

("ConvertTo-JsonLine",
 ["Convert the dictionary to compact single-line JSON (ConvertTo-Json -Compress).",
  "ConvertTo-JsonLine ([ordered]@{a=1;b='x'}) -> {\"a\":1,\"b\":\"x\"}"],
 "function ConvertTo-JsonLine {\n    param([System.Collections.IDictionary]$Data)",
 r"""    $Data | ConvertTo-Json -Compress""",
 ["Assert-Equal (ConvertTo-JsonLine ([ordered]@{a=1;b='x'})) '{\"a\":1,\"b\":\"x\"}'",
  "Assert-Equal (ConvertTo-JsonLine ([ordered]@{ok=$true;n=$null})) '{\"ok\":true,\"n\":null}'"]),

("Test-EmailAddress",
 ["Return $true if the text looks like an email address: local part of letters, digits and ._%+-,",
  "an @, a domain of letters, digits, dots and hyphens, and a final dot-separated alphabetic",
  "suffix of 2 or more letters. Use -match."],
 "function Test-EmailAddress {\n    param([string]$Text)",
 r"""    return [bool]($Text -match '^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$')""",
 ["Assert-Equal (Test-EmailAddress 'a.b@example.com') 'True'", "Assert-Equal (Test-EmailAddress 'no-at-sign.com') 'False'",
  "Assert-Equal (Test-EmailAddress 'x@y.c') 'False'", "Assert-Equal (Test-EmailAddress 'me@sub.host.org') 'True'"]),

("Get-DigitString",
 ["Return all the decimal digits of the text, concatenated in order.", "Get-DigitString 'a1b22c' -> '122'"],
 "function Get-DigitString {\n    param([string]$Text)",
 r"""    -join ([regex]::Matches($Text, '\d') | ForEach-Object { $_.Value })""",
 ["Assert-Equal (Get-DigitString 'a1b22c') '122'", "Assert-Equal (Get-DigitString 'none') ''",
  "Assert-Equal (Get-DigitString 'tel: 555-0199') '5550199'"]),

("Convert-DateFormat",
 ["Convert 'YYYY-MM-DD' to 'DD/MM/YYYY' using a regex with named captures; return 'invalid' when",
  "the text does not match exactly.", "Convert-DateFormat '2024-03-15' -> '15/03/2024'"],
 "function Convert-DateFormat {\n    param([string]$Text)",
 r"""    if ($Text -match '^(?<y>\d{4})-(?<m>\d{2})-(?<d>\d{2})$') {
        "$($Matches.d)/$($Matches.m)/$($Matches.y)"
    } else {
        'invalid'
    }""",
 ["Assert-Equal (Convert-DateFormat '2024-03-15') '15/03/2024'", "Assert-Equal (Convert-DateFormat '15/03/2024') 'invalid'",
  "Assert-Equal (Convert-DateFormat '1999-12-31') '31/12/1999'"]),

("Format-Greeting",
 ["Return a two-line message using an expandable here-string: 'Hello, <Name>!' then 'Welcome.'"],
 "function Format-Greeting {\n    param([string]$Name)",
 '    $text = @"\nHello, $Name!\nWelcome.\n"@\n    $text',
 ["$r = (Format-Greeting 'Ann') -replace \"`r\", ''", "Assert-Equal $r \"Hello, Ann!`nWelcome.\"",
  "$r2 = (Format-Greeting 'Bo') -replace \"`r\", ''", "Assert-Equal $r2 \"Hello, Bo!`nWelcome.\""]),

("Get-NonEmptyLineCount",
 ["Return the number of lines in the text that contain something other than whitespace."],
 "function Get-NonEmptyLineCount {\n    param([string]$Text)",
 r"""    @($Text -split "\r?\n" | Where-Object { $_.Trim() -ne '' }).Count""",
 ["$t = @'\nalpha\n\n   \nbeta\ngamma\n'@", "Assert-Equal (Get-NonEmptyLineCount $t) 3",
  "Assert-Equal (Get-NonEmptyLineCount '') 0"]),

("Get-EnvOrDefault",
 ["Return the value of environment variable Name, or Default when it is unset or empty."],
 "function Get-EnvOrDefault {\n    param([string]$Name, [string]$Default)",
 r"""    $v = [Environment]::GetEnvironmentVariable($Name)
    if ([string]::IsNullOrEmpty($v)) { $Default } else { $v }""",
 ["$env:ORRERY_PS_CASE = 'set-value'", "Assert-Equal (Get-EnvOrDefault 'ORRERY_PS_CASE' 'fallback') 'set-value'",
  "Remove-Item Env:ORRERY_PS_CASE", "Assert-Equal (Get-EnvOrDefault 'ORRERY_PS_CASE' 'fallback') 'fallback'"]),

("Invoke-WithEnvVar",
 ["Set environment variable Name to Value, read it back, remove it again, and return",
  "'<value read>|<still exists afterwards: True/False>'.", "Invoke-WithEnvVar 'FOO' 'x' -> 'x|False'"],
 "function Invoke-WithEnvVar {\n    param([string]$Name, [string]$Value)",
 r"""    Set-Item -Path "Env:$Name" -Value $Value
    $seen = (Get-Item -Path "Env:$Name").Value
    Remove-Item -Path "Env:$Name"
    $after = Test-Path -Path "Env:$Name"
    "$seen|$after" """.rstrip(),
 ["Assert-Equal (Invoke-WithEnvVar 'ORRERY_PS_TMP' 'x') 'x|False'",
  "Assert-Equal (Invoke-WithEnvVar 'ORRERY_PS_TMP' 'two words') 'two words|False'"]),

("Invoke-SafeDivide",
 ["Divide A by B (integers) and return the result; when the division throws return the text 'error'.",
  "Invoke-SafeDivide 10 4 -> 2.5 ; Invoke-SafeDivide 1 0 -> 'error'"],
 "function Invoke-SafeDivide {\n    param([int]$A, [int]$B)",
 r"""    try {
        $A / $B
    } catch {
        'error'
    }""",
 ["Assert-Equal (Invoke-SafeDivide 10 4) '2.5'", "Assert-Equal (Invoke-SafeDivide 1 0) 'error'",
  "Assert-Equal (Invoke-SafeDivide 9 3) '3'"]),

("Get-ChildExitCode",
 ["Run a child PowerShell process that exits with the given Code (pwsh -NoProfile -NonInteractive",
  "-Command \"exit <Code>\") and return the exit code observed via $LASTEXITCODE."],
 "function Get-ChildExitCode {\n    param([int]$Code)",
 r"""    & pwsh -NoProfile -NonInteractive -Command "exit $Code" | Out-Null
    $LASTEXITCODE""",
 ["Assert-Equal (Get-ChildExitCode 0) 0", "Assert-Equal (Get-ChildExitCode 7) 7"]),

("Get-StepLog",
 ["Run a try/catch/finally block that records its steps in order and return them joined with ','.",
  "Steps: 'try' always; then 'ok' if Fail is false, or a throw (recorded as 'catch') if Fail is true;",
  "'finally' always last. Get-StepLog $false -> 'try,ok,finally' ; Get-StepLog $true -> 'try,catch,finally'"],
 "function Get-StepLog {\n    param([bool]$Fail)",
 r"""    $log = @()
    try {
        $log += 'try'
        if ($Fail) { throw 'boom' }
        $log += 'ok'
    } catch {
        $log += 'catch'
    } finally {
        $log += 'finally'
    }
    $log -join ','""",
 ["Assert-Equal (Get-StepLog $false) 'try,ok,finally'", "Assert-Equal (Get-StepLog $true) 'try,catch,finally'"]),

("Remove-EdgeWhitespace",
 ["Return the text with leading and trailing spaces and tabs removed, preserving internal whitespace.",
  "Remove-EdgeWhitespace '  hello   world  ' -> 'hello   world'"],
 "function Remove-EdgeWhitespace {\n    param([string]$Text)",
 r"""    $Text.Trim(' ', "`t")""",
 ["Assert-Equal (Remove-EdgeWhitespace '  hello   world  ') 'hello   world'",
  "Assert-Equal (Remove-EdgeWhitespace \"`t  only`t \") 'only'",
  "Assert-Equal (Remove-EdgeWhitespace '   ') ''",
  "Assert-Equal (Remove-EdgeWhitespace '') ''"]),

("Compress-Whitespace",
 ["Replace runs of spaces and tabs with a single space and trim both ends.",
  "Compress-Whitespace '  a   b  c ' -> 'a b c'"],
 "function Compress-Whitespace {\n    param([string]$Text)",
 r"""    ($Text.Trim() -replace '\s+', ' ')""",
 ["Assert-Equal (Compress-Whitespace '  a   b   c  ') 'a b c'",
  "Assert-Equal (Compress-Whitespace \"`tfoo`t`tbar  baz\") 'foo bar baz'",
  "Assert-Equal (Compress-Whitespace '   ') ''",
  "Assert-Equal (Compress-Whitespace 'single') 'single'"]),

("Get-OrderedUnique",
 ["Return the distinct items in first-seen order (case-sensitive), joined with commas.",
  "Get-OrderedUnique @('b','a','b','c','a') -> 'b,a,c'"],
 "function Get-OrderedUnique {\n    param([string[]]$Items)",
 r"""    $seen = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    $out = [System.Collections.Generic.List[string]]::new()
    foreach ($x in $Items) {
        if ($seen.Add($x)) { $out.Add($x) }
    }
    $out -join ','""",
 ["Assert-Equal (Get-OrderedUnique @('b','a','b','c','a')) 'b,a,c'",
  "Assert-Equal (Get-OrderedUnique @('a b','c','a b')) 'a b,c'",
  "Assert-Equal (Get-OrderedUnique @('only')) 'only'",
  "Assert-Equal (Get-OrderedUnique @()) ''"]),

("Copy-TextRepeat",
 ["Repeat Text Count times (Count >= 0) joined by Separator. Return '' when Count is 0.",
  "Copy-TextRepeat 'ab' 3 '-' -> 'ab-ab-ab'"],
 "function Copy-TextRepeat {\n    param([string]$Text, [int]$Count, [string]$Separator)",
 r"""    if ($Count -le 0) { return '' }
    (@($Text) * $Count) -join $Separator""",
 ["Assert-Equal (Copy-TextRepeat 'ab' 3 '-') 'ab-ab-ab'",
  "Assert-Equal (Copy-TextRepeat 'hi there' 2 ', ') 'hi there, hi there'",
  "Assert-Equal (Copy-TextRepeat 'x' 1 '/') 'x'",
  "Assert-Equal (Copy-TextRepeat 'x' 0 '-') ''"]),

("Add-LineNumbers",
 ["Prefix each line of multi-line Text with its 1-based line number and ': ', joined by LF.",
  "Return '' for empty text."],
 "function Add-LineNumbers {\n    param([string]$Text)",
 r"""    if ($Text -eq '') { return '' }
    $lines = $Text -split "\r?\n"
    $out = for ($i = 0; $i -lt $lines.Count; $i++) { "$($i + 1): $($lines[$i])" }
    $out -join "`n" """,
 ["Assert-Equal (Add-LineNumbers \"alpha`nbeta`ngamma\") \"1: alpha`n2: beta`n3: gamma\"",
  "Assert-Equal (Add-LineNumbers 'one line') '1: one line'",
  "Assert-Equal (Add-LineNumbers \"a`n`nb\") \"1: a`n2: `n3: b\"",
  "Assert-Equal (Add-LineNumbers '') ''"]),

("Remove-CommentLines",
 ["Remove blank/whitespace-only lines and lines whose first non-whitespace character is '#'.",
  "Return remaining lines joined with LF."],
 "function Remove-CommentLines {\n    param([string]$Text)",
 r"""    if ($Text -eq '') { return '' }
    ($Text -split "\r?\n" | Where-Object { $_ -notmatch '^\s*(#|$)' }) -join "`n" """,
 ["$t = \"# header`n`nkey=1`n  # indented`nval=2 # inline`n   \"",
  "Assert-Equal (Remove-CommentLines $t) \"key=1`nval=2 # inline\"",
  "Assert-Equal (Remove-CommentLines '# only comment') ''",
  "Assert-Equal (Remove-CommentLines '') ''"]),

("Add-LineIndent",
 ["Indent every non-empty line in Text by Spaces spaces, leaving empty lines empty; join with LF.",
  "Return '' for empty input."],
 "function Add-LineIndent {\n    param([string]$Text, [int]$Spaces)",
 r"""    if ($Text -eq '') { return '' }
    $pad = ' ' * $Spaces
    $out = foreach ($line in ($Text -split "\r?\n")) {
        if ($line -eq '') { '' } else { "$pad$line" }
    }
    $out -join "`n" """,
 ["Assert-Equal (Add-LineIndent \"a`n`nb\" 2) \"  a`n`n  b\"",
  "Assert-Equal (Add-LineIndent \"x`ny\" 0) \"x`ny\"",
  "Assert-Equal (Add-LineIndent 'hello world' 4) '    hello world'",
  "Assert-Equal (Add-LineIndent '' 3) ''"]),

("Get-ConfigValue",
 ["Text contains 'key=value' lines. Return the value of the last line matching Key (preserving '='",
  "and spaces in the value), or Default if Key is absent."],
 "function Get-ConfigValue {\n    param([string]$Text, [string]$Key, [string]$Default)",
 r"""    $found = $false
    $val = ''
    if ($Text -ne '') {
        foreach ($line in ($Text -split "\r?\n")) {
            $idx = $line.IndexOf('=')
            if ($idx -lt 0) { continue }
            $k = $line.Substring(0, $idx)
            $v = $line.Substring($idx + 1)
            if ($k -ceq $Key) { $val = $v; $found = $true }
        }
    }
    if ($found) { $val } else { $Default }""",
 ["$cfg = \"host=localhost`nurl=http://a?x=1&y=2`nmsg=hello world`nhost=prod\"",
  "Assert-Equal (Get-ConfigValue $cfg 'host' 'fallback') 'prod'",
  "Assert-Equal (Get-ConfigValue $cfg 'url' 'fallback') 'http://a?x=1&y=2'",
  "Assert-Equal (Get-ConfigValue $cfg 'msg' 'fallback') 'hello world'",
  "Assert-Equal (Get-ConfigValue $cfg 'missing' 'fallback') 'fallback'"]),

("Get-DelimitedField",
 ["Split each non-empty line of Text on literal single-character Delimiter, extract the 1-based",
  "Column, and return the extracted values joined with commas."],
 "function Get-DelimitedField {\n    param([string]$Text, [string]$Delimiter, [int]$Column)",
 r"""    if ($Text -eq '') { return '' }
    $out = foreach ($line in ($Text -split "\r?\n")) {
        if ($line -eq '') { continue }
        $parts = $line.Split($Delimiter)
        if ($Column -ge 1 -and $Column -le $parts.Count) { $parts[$Column - 1] } else { '' }
    }
    $out -join ','""",
 ["$t = \"root:x:0`nbin:x:1`ndaemon:x:2\"",
  "Assert-Equal (Get-DelimitedField $t ':' 1) 'root,bin,daemon'",
  "Assert-Equal (Get-DelimitedField $t ':' 3) '0,1,2'",
  "Assert-Equal (Get-DelimitedField 'a|hello world|c' '|' 2) 'hello world'",
  "Assert-Equal (Get-DelimitedField '' ',' 1) ''"]),

("Limit-IntRange",
 ["Clamp integer Value into the inclusive range [Min, Max] (Min <= Max).",
  "Limit-IntRange 15 0 10 -> 10"],
 "function Limit-IntRange {\n    param([int]$Value, [int]$Min, [int]$Max)",
 r"""    if ($Value -lt $Min) { return $Min }
    if ($Value -gt $Max) { return $Max }
    return $Value""",
 ["Assert-Equal (Limit-IntRange 15 0 10) 10",
  "Assert-Equal (Limit-IntRange -5 0 10) 0",
  "Assert-Equal (Limit-IntRange 7 0 10) 7",
  "Assert-Equal (Limit-IntRange -3 -10 -1) -3"]),

("Format-DurationHms",
 ["Format a non-negative integer number of seconds as 'HH:MM:SS' with at least 2 digits per field.",
  "Format-DurationHms 3661 -> '01:01:01'"],
 "function Format-DurationHms {\n    param([int]$Seconds)",
 r"""    $h = [math]::Floor($Seconds / 3600)
    $m = [math]::Floor(($Seconds % 3600) / 60)
    $s = $Seconds % 60
    '{0:D2}:{1:D2}:{2:D2}' -f [int]$h, [int]$m, [int]$s""",
 ["Assert-Equal (Format-DurationHms 0) '00:00:00'",
  "Assert-Equal (Format-DurationHms 3661) '01:01:01'",
  "Assert-Equal (Format-DurationHms 59) '00:00:59'",
  "Assert-Equal (Format-DurationHms 360000) '100:00:00'"]),

("Format-GroupedInt",
 ["Format a signed integer with comma thousand separators using invariant culture.",
  "Format-GroupedInt -1234567 -> '-1,234,567'"],
 "function Format-GroupedInt {\n    param([long]$Number)",
 r"""    $Number.ToString('N0', [Globalization.CultureInfo]::InvariantCulture)""",
 ["Assert-Equal (Format-GroupedInt 0) '0'",
  "Assert-Equal (Format-GroupedInt 999) '999'",
  "Assert-Equal (Format-GroupedInt 1000) '1,000'",
  "Assert-Equal (Format-GroupedInt -1234567) '-1,234,567'"]),

("Test-LeapYear",
 ["Return $true if Year is a Gregorian leap year, otherwise $false.",
  "Test-LeapYear 2024 -> True ; Test-LeapYear 1900 -> False"],
 "function Test-LeapYear {\n    param([int]$Year)",
 r"""    return (($Year % 4 -eq 0 -and $Year % 100 -ne 0) -or ($Year % 400 -eq 0))""",
 ["Assert-Equal (Test-LeapYear 2024) 'True'",
  "Assert-Equal (Test-LeapYear 1900) 'False'",
  "Assert-Equal (Test-LeapYear 2000) 'True'",
  "Assert-Equal (Test-LeapYear 2023) 'False'"]),

("Get-MonthDays",
 ["Given a fixed 'YYYY-MM' string, return the number of days in that month as a string, or 'invalid'",
  "if the format is wrong or the month is not 01..12."],
 "function Get-MonthDays {\n    param([string]$YearMonth)",
 r"""    if ($YearMonth -notmatch '^(?<y>\d{4})-(?<m>\d{2})$') { return 'invalid' }
    $y = [int]$Matches.y; $m = [int]$Matches.m
    if ($y -lt 1 -or $m -lt 1 -or $m -gt 12) { return 'invalid' }
    [string][datetime]::DaysInMonth($y, $m)""",
 ["Assert-Equal (Get-MonthDays '2024-02') '29'",
  "Assert-Equal (Get-MonthDays '2023-02') '28'",
  "Assert-Equal (Get-MonthDays '2024-04') '30'",
  "Assert-Equal (Get-MonthDays '2024-13') 'invalid'"]),

("Get-PathFileName",
 ["Pure string basename of a POSIX path (no filesystem access), stripping trailing slashes.",
  "'/' and '///' -> '/', '' -> ''."],
 "function Get-PathFileName {\n    param([string]$Path)",
 r"""    if ($Path -eq '') { return '' }
    $p = $Path.TrimEnd('/')
    if ($p -eq '') { return '/' }
    $idx = $p.LastIndexOf('/')
    if ($idx -lt 0) { $p } else { $p.Substring($idx + 1) }""",
 ["Assert-Equal (Get-PathFileName '/usr/local/bin/pwsh') 'pwsh'",
  "Assert-Equal (Get-PathFileName '/var/log///') 'log'",
  "Assert-Equal (Get-PathFileName '///') '/'",
  "Assert-Equal (Get-PathFileName 'my file.txt') 'my file.txt'",
  "Assert-Equal (Get-PathFileName '') ''"]),

("Get-PathParent",
 ["Pure string dirname of a POSIX path (no filesystem access).",
  "'/a/b/c' -> '/a/b', '/a' -> '/', 'file' -> '.', '/' -> '/', '' -> '.'."],
 "function Get-PathParent {\n    param([string]$Path)",
 r"""    if ($Path -eq '') { return '.' }
    $p = $Path.TrimEnd('/')
    if ($p -eq '') { return '/' }
    $idx = $p.LastIndexOf('/')
    if ($idx -lt 0) { return '.' }
    $parent = $p.Substring(0, $idx).TrimEnd('/')
    if ($parent -eq '') { '/' } else { $parent }""",
 ["Assert-Equal (Get-PathParent '/a/b/c') '/a/b'",
  "Assert-Equal (Get-PathParent '/a/') '/'",
  "Assert-Equal (Get-PathParent 'file.txt') '.'",
  "Assert-Equal (Get-PathParent '/a//b/') '/a'",
  "Assert-Equal (Get-PathParent '/') '/'"]),

("Get-PathExt",
 ["Pure string extension (without dot) of a POSIX path. Dotfiles without another dot (e.g. '.env',",
  "'/a/.bashrc') and files with no dot return ''."],
 "function Get-PathExt {\n    param([string]$Path)",
 r"""    $p = $Path.TrimEnd('/')
    $slash = $p.LastIndexOf('/')
    $base = if ($slash -lt 0) { $p } else { $p.Substring($slash + 1) }
    $stripped = if ($base.StartsWith('.')) { $base.Substring(1) } else { $base }
    $dot = $stripped.LastIndexOf('.')
    if ($dot -lt 0) { '' } else { $stripped.Substring($dot + 1) }""",
 ["Assert-Equal (Get-PathExt '/tmp/archive.tar.gz') 'gz'",
  "Assert-Equal (Get-PathExt '/home/u/.bashrc') ''",
  "Assert-Equal (Get-PathExt '/dir.v1/README') ''",
  "Assert-Equal (Get-PathExt '.config.json') 'json'"]),

("Test-Identifier",
 ["Return $true if Text is a valid ASCII identifier (starts with letter or '_', followed by letters,",
  "digits, or '_'), otherwise $false."],
 "function Test-Identifier {\n    param([string]$Text)",
 r"""    return [bool]($Text -cmatch '^[A-Za-z_][A-Za-z0-9_]*$')""",
 ["Assert-Equal (Test-Identifier '_foo_1') 'True'",
  "Assert-Equal (Test-Identifier '1abc') 'False'",
  "Assert-Equal (Test-Identifier 'a-b') 'False'",
  "Assert-Equal (Test-Identifier '') 'False'"]),

("Format-EnvBlock",
 ["Using an expandable here-string, return a three-line config block:",
  "HOST=<HostName>, PORT=<Port>, ENV=<EnvName>."],
 "function Format-EnvBlock {\n    param([string]$HostName, [int]$Port, [string]$EnvName)",
 '    $text = @"\nHOST=$HostName\nPORT=$Port\nENV=$EnvName\n"@\n    $text',
 ["$r1 = (Format-EnvBlock 'db.local' 5432 'prod') -replace \"`r\", ''",
  "Assert-Equal $r1 \"HOST=db.local`nPORT=5432`nENV=prod\"",
  "$r2 = (Format-EnvBlock '127.0.0.1' 8080 'dev') -replace \"`r\", ''",
  "Assert-Equal $r2 \"HOST=127.0.0.1`nPORT=8080`nENV=dev\"",
  "$r3 = (Format-EnvBlock 'my host' 80 'qa') -replace \"`r\", ''",
  "Assert-Equal $r3 \"HOST=my host`nPORT=80`nENV=qa\""]),

("Get-PortStatusCode",
 ["Validate PortText as a TCP port number: return 0 if it is a base-10 integer in 1..65535,",
  "1 if it is not a valid base-10 integer, and 2 if it is an integer outside 1..65535."],
 "function Get-PortStatusCode {\n    param([string]$PortText)",
 r"""    if ($PortText -notmatch '^-?\d+$') { return 1 }
    [long]$val = 0
    if (-not [long]::TryParse($PortText, [ref]$val)) { return 2 }
    if ($val -lt 1 -or $val -gt 65535) { return 2 }
    return 0""",
 ["Assert-Equal (Get-PortStatusCode '8080') 0",
  "Assert-Equal (Get-PortStatusCode '0') 2",
  "Assert-Equal (Get-PortStatusCode '70000') 2",
  "Assert-Equal (Get-PortStatusCode 'abc') 1",
  "Assert-Equal (Get-PortStatusCode '') 1"]),

("ConvertTo-CamelCase",
 ["Convert snake_case Text (ignoring leading, trailing, or repeated underscores) to lowerCamelCase.",
  "ConvertTo-CamelCase '__foo_bar_baz' -> 'fooBarBaz'"],
 "function ConvertTo-CamelCase {\n    param([string]$Text)",
 r"""    $parts = $Text.ToLowerInvariant() -split '_' | Where-Object { $_ -ne '' }
    $out = ''
    $first = $true
    foreach ($p in $parts) {
        if ($first) { $out += $p; $first = $false }
        else { $out += $p.Substring(0, 1).ToUpperInvariant() + $p.Substring(1) }
    }
    $out""",
 ["$c1 = ConvertTo-CamelCase '__foo_bar_baz'; Assert-Equal $c1 'fooBarBaz'; Assert-Equal ($c1 -ceq 'fooBarBaz') 'True'",
  "$c2 = ConvertTo-CamelCase 'HTTP_STATUS_CODE'; Assert-Equal ($c2 -ceq 'httpStatusCode') 'True'",
  "Assert-Equal ((ConvertTo-CamelCase 'single') -ceq 'single') 'True'",
  "Assert-Equal (ConvertTo-CamelCase '___') ''"]),

("Invoke-ArrayRotate",
 ["Rotate Items left by Steps (non-negative) positions and return them joined with commas.",
  "Return '' when Items is empty."],
 "function Invoke-ArrayRotate {\n    param([string[]]$Items, [int]$Steps)",
 r"""    if ($null -eq $Items -or $Items.Count -eq 0) { return '' }
    $n = $Items.Count
    $k = $Steps % $n
    $out = for ($i = 0; $i -lt $n; $i++) { $Items[($i + $k) % $n] }
    $out -join ','""",
 ["Assert-Equal (Invoke-ArrayRotate @('a','b','c','d','e') 2) 'c,d,e,a,b'",
  "Assert-Equal (Invoke-ArrayRotate @('a','b','c') 7) 'b,c,a'",
  "Assert-Equal (Invoke-ArrayRotate @('x y','z') 0) 'x y,z'",
  "Assert-Equal (Invoke-ArrayRotate @() 3) ''"]),

("Split-ArrayChunks",
 ["Split Items into chunks of Size (>= 1), joining items inside a chunk with ',' and chunks with '|'.",
  "Split-ArrayChunks @('a','b','c','d','e') 2 -> 'a,b|c,d|e'"],
 "function Split-ArrayChunks {\n    param([string[]]$Items, [int]$Size)",
 r"""    if ($null -eq $Items -or $Items.Count -eq 0) { return '' }
    $chunks = [System.Collections.Generic.List[string]]::new()
    for ($i = 0; $i -lt $Items.Count; $i += $Size) {
        $end = [math]::Min($i + $Size - 1, $Items.Count - 1)
        $chunks.Add(($Items[$i..$end] -join ','))
    }
    $chunks -join '|'""",
 ["Assert-Equal (Split-ArrayChunks @('a','b','c','d','e') 2) 'a,b|c,d|e'",
  "Assert-Equal (Split-ArrayChunks @('a b','c') 3) 'a b,c'",
  "Assert-Equal (Split-ArrayChunks @('x','y') 1) 'x|y'",
  "Assert-Equal (Split-ArrayChunks @() 3) ''"]),

("Compress-AdjacentLines",
 ["Collapse consecutive identical lines (case-sensitive) in multi-line Text into one line,",
  "preserving non-adjacent duplicates, joined with LF."],
 "function Compress-AdjacentLines {\n    param([string]$Text)",
 r"""    if ($Text -eq '') { return '' }
    $out = [System.Collections.Generic.List[string]]::new()
    $first = $true; $prev = ''
    foreach ($line in ($Text -split "\r?\n")) {
        if ($first -or ($line -cne $prev)) {
            $out.Add($line)
            $prev = $line; $first = $false
        }
    }
    $out -join "`n" """,
 ["Assert-Equal (Compress-AdjacentLines \"a`na`nb`na`na\") \"a`nb`na\"",
  "Assert-Equal (Compress-AdjacentLines \"x y`nx y`nz\") \"x y`nz\"",
  "Assert-Equal (Compress-AdjacentLines 'solo') 'solo'",
  "Assert-Equal (Compress-AdjacentLines '') ''"]),

("Get-TopWords",
 ["Count ASCII alphanumeric words ([A-Za-z0-9]+) case-insensitively (lower-cased) in Text.",
  "Return the top TopN as 'word:count' sorted by count descending, ties by word ascending, joined with ','."],
 "function Get-TopWords {\n    param([string]$Text, [int]$TopN)",
 r"""    $counts = [hashtable]::new([StringComparer]::Ordinal)
    foreach ($m in [regex]::Matches($Text.ToLowerInvariant(), '[a-z0-9]+')) {
        $w = $m.Value
        $counts[$w] = ($counts[$w] ?? 0) + 1
    }
    if ($counts.Count -eq 0) { return '' }
    $sorted = $counts.GetEnumerator() | Sort-Object @{Expression={-$_.Value}}, @{Expression={$_.Key}} | Select-Object -First $TopN
    ($sorted | ForEach-Object { "$($_.Key):$($_.Value)" }) -join ','""",
 ["Assert-Equal (Get-TopWords 'Cat dog cat! Bird dog, cat.' 2) 'cat:3,dog:2'",
  "Assert-Equal (Get-TopWords 'b a c a b' 3) 'a:2,b:2,c:1'",
  "Assert-Equal (Get-TopWords 'only' 5) 'only:1'",
  "Assert-Equal (Get-TopWords '...' 3) ''"]),

("ConvertFrom-DotEnv",
 ["Parse multi-line .env Text: ignore blank lines and '#' comments, trim key and value, strip one",
  "pair of matching surrounding single or double quotes from value, last assignment wins.",
  "Return sorted 'key=value' pairs joined with ';'."],
 "function ConvertFrom-DotEnv {\n    param([string]$Text)",
 r"""    $map = [hashtable]::new([StringComparer]::Ordinal)
    if ($Text -ne '') {
        foreach ($line in ($Text -split "\r?\n")) {
            if ($line -match '^\s*(#|$)') { continue }
            $idx = $line.IndexOf('=')
            if ($idx -lt 0) { continue }
            $k = $line.Substring(0, $idx).Trim()
            $v = $line.Substring($idx + 1).Trim()
            if ($v.Length -ge 2 -and (($v.StartsWith('"') -and $v.EndsWith('"')) -or ($v.StartsWith("'") -and $v.EndsWith("'")))) {
                $v = $v.Substring(1, $v.Length - 2)
            }
            $map[$k] = $v
        }
    }
    if ($map.Count -eq 0) { return '' }
    $keys = [string[]]$map.Keys
    [array]::Sort($keys, [StringComparer]::Ordinal)
    ($keys | ForEach-Object { "$_=$($map[$_])" }) -join ';'""",
 ["$envtxt = \"# comment`nB = `\"hello world`\"`nA='1'`nB=override`n  C = plain  \"",
  "Assert-Equal (ConvertFrom-DotEnv $envtxt) 'A=1;B=override;C=plain'",
  "Assert-Equal (ConvertFrom-DotEnv 'MSG=\"two words\"') 'MSG=two words'",
  "Assert-Equal (ConvertFrom-DotEnv '# nothing here') ''"]),

("ConvertFrom-QueryString",
 ["Parse URL query string Query (optional leading '?'). Split on '&', ignore empty segments, decode",
  "'+' and '%20' to space, last value wins on duplicate keys. Return sorted 'k=v' joined with ','."],
 "function ConvertFrom-QueryString {\n    param([string]$Query)",
 r"""    $q = if ($Query.StartsWith('?')) { $Query.Substring(1) } else { $Query }
    if ($q -eq '') { return '' }
    $map = [hashtable]::new([StringComparer]::Ordinal)
    foreach ($seg in ($q -split '&')) {
        if ($seg -eq '') { continue }
        $idx = $seg.IndexOf('=')
        if ($idx -ge 0) {
            $k = $seg.Substring(0, $idx); $v = $seg.Substring($idx + 1)
        } else {
            $k = $seg; $v = ''
        }
        $k = $k.Replace('+', ' ').Replace('%20', ' ')
        $v = $v.Replace('+', ' ').Replace('%20', ' ')
        $map[$k] = $v
    }
    if ($map.Count -eq 0) { return '' }
    $keys = [string[]]$map.Keys
    [array]::Sort($keys, [StringComparer]::Ordinal)
    ($keys | ForEach-Object { "$_=$($map[$_])" }) -join ','""",
 ["Assert-Equal (ConvertFrom-QueryString '?b=hello+world&a=1&a=2') 'a=2,b=hello world'",
  "Assert-Equal (ConvertFrom-QueryString 'name=Ann%20Lee&flag=') 'flag=,name=Ann Lee'",
  "Assert-Equal (ConvertFrom-QueryString '&&x=1&&') 'x=1'",
  "Assert-Equal (ConvertFrom-QueryString '?') ''"]),

("Get-LogLevelCounts",
 ["Count lines in Text that start with '[LEVEL] ' (where LEVEL is uppercase letters [A-Z]+),",
  "ignoring all other lines. Return sorted 'LEVEL=count' pairs joined with commas."],
 "function Get-LogLevelCounts {\n    param([string]$Text)",
 r"""    $counts = [hashtable]::new([StringComparer]::Ordinal)
    if ($Text -ne '') {
        foreach ($line in ($Text -split "\r?\n")) {
            if ($line -cmatch '^\[([A-Z]+)\] ') {
                $lvl = $Matches[1]
                $counts[$lvl] = ($counts[$lvl] ?? 0) + 1
            }
        }
    }
    if ($counts.Count -eq 0) { return '' }
    $keys = [string[]]$counts.Keys
    [array]::Sort($keys, [StringComparer]::Ordinal)
    ($keys | ForEach-Object { "$_=$($counts[$_])" }) -join ','""",
 ["$logs = \"[INFO] start`n[WARN] slow`nmalformed line`n[INFO] done`n[ERROR] fail\"",
  "Assert-Equal (Get-LogLevelCounts $logs) 'ERROR=1,INFO=2,WARN=1'",
  "Assert-Equal (Get-LogLevelCounts '[DEBUG] only') 'DEBUG=1'",
  "Assert-Equal (Get-LogLevelCounts 'no brackets here') ''"]),

("Format-ByteSize",
 ["Format non-negative integer Bytes as '<n> B' when < 1024; otherwise divide by 1024 up to",
  "KB, MB, or GB (base 1024) formatted to 1 decimal place (invariant culture). 1536 -> '1.5 KB'."],
 "function Format-ByteSize {\n    param([long]$Bytes)",
 r"""    if ($Bytes -lt 1024) { return "$Bytes B" }
    $units = @('KB', 'MB', 'GB')
    [double]$v = $Bytes / 1024.0
    $i = 0
    while ($v -ge 1024.0 -and $i -lt 2) { $v /= 1024.0; $i++ }
    $v.ToString('0.0', [Globalization.CultureInfo]::InvariantCulture) + ' ' + $units[$i]""",
 ["Assert-Equal (Format-ByteSize 0) '0 B'",
  "Assert-Equal (Format-ByteSize 512) '512 B'",
  "Assert-Equal (Format-ByteSize 1536) '1.5 KB'",
  "Assert-Equal (Format-ByteSize 1048576) '1.0 MB'",
  "Assert-Equal (Format-ByteSize 1610612736) '1.5 GB'"]),

("ConvertTo-HexString",
 ["Convert non-negative integer Number to uppercase hexadecimal zero-padded to at least MinWidth.",
  "ConvertTo-HexString 255 4 -> '00FF'"],
 "function ConvertTo-HexString {\n    param([long]$Number, [int]$MinWidth)",
 r"""    $Number.ToString("X$MinWidth", [Globalization.CultureInfo]::InvariantCulture)""",
 ["$h1 = ConvertTo-HexString 255 4; Assert-Equal $h1 '00FF'; Assert-Equal ($h1 -ceq '00FF') 'True'",
  "Assert-Equal (ConvertTo-HexString 0 2) '00'",
  "Assert-Equal (ConvertTo-HexString 4096 2) '1000'",
  "Assert-Equal ((ConvertTo-HexString 10 1) -ceq 'A') 'True'"]),

("Test-CalendarDate",
 ["Return $true if Text is an exact 'YYYY-MM-DD' valid Gregorian calendar date (year >= 0001),",
  "otherwise $false."],
 "function Test-CalendarDate {\n    param([string]$Text)",
 r"""    if ($Text -notmatch '^\d{4}-\d{2}-\d{2}$') { return $false }
    [datetime]$dt = [datetime]::MinValue
    return [datetime]::TryParseExact($Text, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::None, [ref]$dt)""",
 ["Assert-Equal (Test-CalendarDate '2024-02-29') 'True'",
  "Assert-Equal (Test-CalendarDate '2023-02-29') 'False'",
  "Assert-Equal (Test-CalendarDate '2024-04-31') 'False'",
  "Assert-Equal (Test-CalendarDate '0000-01-01') 'False'",
  "Assert-Equal (Test-CalendarDate '2024-1-5') 'False'"]),

("Get-DateQuarter",
 ["Given a fixed 'YYYY-MM-DD' string, return 'YYYY-Q<1-4>' if it is a valid calendar date,",
  "otherwise return 'invalid'. Get-DateQuarter '2025-10-01' -> '2025-Q4'"],
 "function Get-DateQuarter {\n    param([string]$Text)",
 r"""    if ($Text -notmatch '^\d{4}-\d{2}-\d{2}$') { return 'invalid' }
    [datetime]$dt = [datetime]::MinValue
    if (-not [datetime]::TryParseExact($Text, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture, [Globalization.DateTimeStyles]::None, [ref]$dt)) {
        return 'invalid'
    }
    $q = [math]::Floor(($dt.Month - 1) / 3) + 1
    '{0:D4}-Q{1}' -f $dt.Year, [int]$q""",
 ["Assert-Equal (Get-DateQuarter '2025-01-15') '2025-Q1'",
  "Assert-Equal (Get-DateQuarter '2025-10-01') '2025-Q4'",
  "Assert-Equal (Get-DateQuarter '2024-06-30') '2024-Q2'",
  "Assert-Equal (Get-DateQuarter '2023-02-29') 'invalid'"]),

("Resolve-LexicalPath",
 ["Pure string POSIX path normalizer (no filesystem access): collapse repeated '/', resolve '.' and",
  "'..', never ascend above '/' for absolute paths, preserve needed '..' for relative paths,",
  "and return '.' for an empty/current relative path."],
 "function Resolve-LexicalPath {\n    param([string]$Path)",
 r"""    $abs = $Path.StartsWith('/')
    $stack = [System.Collections.Generic.List[string]]::new()
    foreach ($seg in ($Path -split '/')) {
        if ($seg -eq '' -or $seg -eq '.') { continue }
        elseif ($seg -eq '..') {
            if ($stack.Count -gt 0 -and $stack[$stack.Count - 1] -ne '..') {
                $stack.RemoveAt($stack.Count - 1)
            } elseif (-not $abs) {
                $stack.Add('..')
            }
        } else {
            $stack.Add($seg)
        }
    }
    $joined = $stack -join '/'
    if ($abs) { "/$joined" } elseif ($joined -eq '') { '.' } else { $joined }""",
 ["Assert-Equal (Resolve-LexicalPath '/a/b/../c//./d') '/a/c/d'",
  "Assert-Equal (Resolve-LexicalPath '/../../etc/') '/etc'",
  "Assert-Equal (Resolve-LexicalPath 'a/../../b') '../b'",
  "Assert-Equal (Resolve-LexicalPath 'a/..') '.'",
  "Assert-Equal (Resolve-LexicalPath '/') '/'"]),

("Update-PathPrefix",
 ["Pure string POSIX prefix replacement: replace OldPrefix with NewPrefix only on a full path",
  "segment boundary; otherwise return Path unchanged."],
 "function Update-PathPrefix {\n    param([string]$Path, [string]$OldPrefix, [string]$NewPrefix)",
 r"""    $old = if ($OldPrefix -eq '/') { '/' } else { $OldPrefix.TrimEnd('/') }
    $new = if ($NewPrefix -eq '/') { '/' } else { $NewPrefix.TrimEnd('/') }
    if ($Path -ceq $old) { return $new }
    if ($old -eq '/' -and $Path.StartsWith('/')) { return "$new$Path" }
    if ($Path.StartsWith("$old/", [StringComparison]::Ordinal)) { return $new + $Path.Substring($old.Length) }
    return $Path""",
 ["Assert-Equal (Update-PathPrefix '/srv/app/bin/run' '/srv/app' '/opt/app') '/opt/app/bin/run'",
  "Assert-Equal (Update-PathPrefix '/srv/app2/bin' '/srv/app' '/opt/app') '/srv/app2/bin'",
  "Assert-Equal (Update-PathPrefix '/srv/app' '/srv/app/' '/opt/v2/') '/opt/v2'",
  "Assert-Equal (Update-PathPrefix '/srv/my app/file' '/srv/my app' '/var/data') '/var/data/file'"]),

("Split-CliArgs",
 ["Parse CLI tokens supporting --flag (value true), --key=value, --key value, and '--' (all",
  "following tokens are positional). Return 'opts:<sorted k=v,...>|pos:<p1,p2,...>'."],
 "function Split-CliArgs {\n    param([string[]]$Tokens)",
 r"""    $opts = [hashtable]::new([StringComparer]::Ordinal)
    $pos = [System.Collections.Generic.List[string]]::new()
    $end = $false
    $n = if ($null -eq $Tokens) { 0 } else { $Tokens.Count }
    for ($i = 0; $i -lt $n; $i++) {
        $tok = $Tokens[$i]
        if ($end) { $pos.Add($tok) }
        elseif ($tok -eq '--') { $end = $true }
        elseif ($tok -match '^--([^=]+)=(.*)$') { $opts[$Matches[1]] = $Matches[2] }
        elseif ($tok.StartsWith('--') -and $tok.Length -gt 2) {
            $k = $tok.Substring(2)
            if (($i + 1) -lt $n -and -not $Tokens[$i + 1].StartsWith('--')) {
                $opts[$k] = $Tokens[$i + 1]; $i++
            } else {
                $opts[$k] = 'true'
            }
        } else {
            $pos.Add($tok)
        }
    }
    $optStr = ''
    if ($opts.Count -gt 0) {
        $keys = [string[]]$opts.Keys
        [array]::Sort($keys, [StringComparer]::Ordinal)
        $optStr = ($keys | ForEach-Object { "$_=$($opts[$_])" }) -join ','
    }
    "opts:$optStr|pos:$($pos -join ',')" """,
 ["Assert-Equal (Split-CliArgs @('--verbose','--out=a.txt','--dir','/tmp','file1','--','--notflag')) 'opts:dir=/tmp,out=a.txt,verbose=true|pos:file1,--notflag'",
  "Assert-Equal (Split-CliArgs @('--msg','hello world','p1')) 'opts:msg=hello world|pos:p1'",
  "Assert-Equal (Split-CliArgs @('a','b')) 'opts:|pos:a,b'",
  "Assert-Equal (Split-CliArgs @()) 'opts:|pos:'"]),

("Expand-ShortFlags",
 ["Expand combined short CLI flags like '-abc' (2+ alnum chars after single '-') into '-a', '-b', '-c'.",
  "Leave '--long', '-', '-a', and non-flags unchanged; stop expanding after '--'. Join output with '|'."],
 "function Expand-ShortFlags {\n    param([string[]]$Tokens)",
 r"""    $out = [System.Collections.Generic.List[string]]::new()
    $end = $false
    foreach ($tok in $Tokens) {
        if ($end) { $out.Add($tok) }
        elseif ($tok -eq '--') { $end = $true; $out.Add($tok) }
        elseif ($tok -cmatch '^-[A-Za-z0-9]{2,}$') {
            for ($i = 1; $i -lt $tok.Length; $i++) { $out.Add('-' + $tok[$i]) }
        } else {
            $out.Add($tok)
        }
    }
    $out -join '|'""",
 ["Assert-Equal (Expand-ShortFlags @('-abc','--long','-x','file')) '-a|-b|-c|--long|-x|file'",
  "Assert-Equal (Expand-ShortFlags @('-ab','--','-cd')) '-a|-b|--|-cd'",
  "Assert-Equal (Expand-ShortFlags @('-','a b')) '-|a b'",
  "Assert-Equal (Expand-ShortFlags @()) ''"]),

("Get-Hashtags",
 ["Extract all #tag tokens ([A-Za-z0-9_]+ after '#', preceded by start or whitespace), lower-cased",
  "without '#', unique, sorted, joined with commas."],
 "function Get-Hashtags {\n    param([string]$Text)",
 r"""    $set = [System.Collections.Generic.HashSet[string]]::new([StringComparer]::Ordinal)
    foreach ($m in [regex]::Matches($Text, '(?:^|\s)#([A-Za-z0-9_]+)')) {
        [void]$set.Add($m.Groups[1].Value.ToLowerInvariant())
    }
    if ($set.Count -eq 0) { return '' }
    $arr = [string[]]$set
    [array]::Sort($arr, [StringComparer]::Ordinal)
    $arr -join ','""",
 ["Assert-Equal (Get-Hashtags 'Hi #Pwsh and #dev_ops! Also #pwsh not#tag #2025.') '2025,dev_ops,pwsh'",
  "Assert-Equal (Get-Hashtags '#Solo') 'solo'",
  "Assert-Equal (Get-Hashtags 'no tags here #') ''",
  "Assert-Equal (Get-Hashtags '') ''"]),

("Protect-AccountNumber",
 ["Replace every ASCII digit in Text with '*' except the last 4 digits, preserving non-digits.",
  "If there are 4 or fewer digits, return Text unchanged."],
 "function Protect-AccountNumber {\n    param([string]$Text)",
 r"""    $total = ([regex]::Matches($Text, '[0-9]')).Count
    $toMask = $total - 4
    if ($toMask -le 0) { return $Text }
    $sb = [System.Text.StringBuilder]::new($Text.Length)
    foreach ($ch in $Text.ToCharArray()) {
        if ($ch -ge '0' -and $ch -le '9' -and $toMask -gt 0) {
            [void]$sb.Append('*'); $toMask--
        } else {
            [void]$sb.Append($ch)
        }
    }
    $sb.ToString()""",
 ["Assert-Equal (Protect-AccountNumber '4111-2222-3333-4444') '****-****-****-4444'",
  "Assert-Equal (Protect-AccountNumber 'acct 123456') 'acct **3456'",
  "Assert-Equal (Protect-AccountNumber '12-34') '12-34'",
  "Assert-Equal (Protect-AccountNumber '') ''"]),

("Get-KeyTotals",
 ["Pairs are 'key:int' strings. Sum integer values per key using a hashtable and return sorted",
  "'key=sum' pairs joined with commas. Get-KeyTotals @('a:3','b:2','a:-1') -> 'a=2,b=2'"],
 "function Get-KeyTotals {\n    param([string[]]$Pairs)",
 r"""    $sums = [hashtable]::new([StringComparer]::Ordinal)
    foreach ($item in $Pairs) {
        $idx = $item.IndexOf(':')
        if ($idx -lt 0) { continue }
        $k = $item.Substring(0, $idx)
        $v = [int]$item.Substring($idx + 1)
        $sums[$k] = ($sums[$k] ?? 0) + $v
    }
    if ($sums.Count -eq 0) { return '' }
    $keys = [string[]]$sums.Keys
    [array]::Sort($keys, [StringComparer]::Ordinal)
    ($keys | ForEach-Object { "$_=$($sums[$_])" }) -join ','""",
 ["Assert-Equal (Get-KeyTotals @('a:3','b:2','a:-1','c:5')) 'a=2,b=2,c=5'",
  "Assert-Equal (Get-KeyTotals @('k 1:4','k 1:-4')) 'k 1=0'",
  "Assert-Equal (Get-KeyTotals @('only:7')) 'only=7'",
  "Assert-Equal (Get-KeyTotals @()) ''"]),

("Merge-KeyValueMaps",
 ["Base and Override are comma-separated 'k=v' strings (either may be empty). Merge them so",
  "Override wins on shared keys, returning sorted 'k=v' pairs joined with commas."],
 "function Merge-KeyValueMaps {\n    param([string]$Base, [string]$Override)",
 r"""    $map = [hashtable]::new([StringComparer]::Ordinal)
    foreach ($src in @($Base, $Override)) {
        if ($src -eq '') { continue }
        foreach ($pair in ($src -split ',')) {
            $idx = $pair.IndexOf('=')
            if ($idx -lt 0) { continue }
            $map[$pair.Substring(0, $idx)] = $pair.Substring($idx + 1)
        }
    }
    if ($map.Count -eq 0) { return '' }
    $keys = [string[]]$map.Keys
    [array]::Sort($keys, [StringComparer]::Ordinal)
    ($keys | ForEach-Object { "$_=$($map[$_])" }) -join ','""",
 ["Assert-Equal (Merge-KeyValueMaps 'b=1,a=2' 'b=9,c=3') 'a=2,b=9,c=3'",
  "Assert-Equal (Merge-KeyValueMaps '' 'x=hello world') 'x=hello world'",
  "Assert-Equal (Merge-KeyValueMaps 'k=v' '') 'k=v'",
  "Assert-Equal (Merge-KeyValueMaps '' '') ''"]),

("Sort-ScoreRecords",
 ["Records are 'name:score' strings (integer score). Sort by score descending, breaking ties by",
  "name ascending, and return joined with commas."],
 "function Sort-ScoreRecords {\n    param([string[]]$Records)",
 r"""    if ($null -eq $Records -or $Records.Count -eq 0) { return '' }
    $parsed = foreach ($r in $Records) {
        $idx = $r.LastIndexOf(':')
        [pscustomobject]@{ Name = $r.Substring(0, $idx); Score = [int]$r.Substring($idx + 1); Raw = $r }
    }
    ($parsed | Sort-Object @{Expression={-$_.Score}}, @{Expression={$_.Name}} | ForEach-Object { $_.Raw }) -join ','""",
 ["Assert-Equal (Sort-ScoreRecords @('bob:10','amy:20','zed:10','cal:20')) 'amy:20,cal:20,bob:10,zed:10'",
  "Assert-Equal (Sort-ScoreRecords @('a:-5','b:0','c:-5')) 'b:0,a:-5,c:-5'",
  "Assert-Equal (Sort-ScoreRecords @('solo:1')) 'solo:1'",
  "Assert-Equal (Sort-ScoreRecords @()) ''"]),

("Sort-SemVer",
 ["Versions are semver strings MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH-PRERELEASE.",
  "Sort ascending (numeric major, minor, patch; prerelease before release of same version;",
  "prereleases tie-break lexically) and return joined with commas."],
 "function Sort-SemVer {\n    param([string[]]$Versions)",
 r"""    if ($null -eq $Versions -or $Versions.Count -eq 0) { return '' }
    $parsed = foreach ($v in $Versions) {
        $dash = $v.IndexOf('-')
        if ($dash -ge 0) { $base = $v.Substring(0, $dash); $pre = $v.Substring($dash + 1); $rel = 0 }
        else { $base = $v; $pre = ''; $rel = 1 }
        $p = $base -split '\.'
        [pscustomobject]@{ Maj = [int]$p[0]; Min = [int]$p[1]; Pat = [int]$p[2]; Rel = $rel; Pre = $pre; Raw = $v }
    }
    ($parsed | Sort-Object Maj, Min, Pat, Rel, Pre | ForEach-Object { $_.Raw }) -join ','""",
 ["Assert-Equal (Sort-SemVer @('1.10.0','1.2.0','1.2.0-beta','1.2.0-alpha','0.9.9')) '0.9.9,1.2.0-alpha,1.2.0-beta,1.2.0,1.10.0'",
  "Assert-Equal (Sort-SemVer @('2.0.0','2.0.0-rc1')) '2.0.0-rc1,2.0.0'",
  "Assert-Equal (Sort-SemVer @('1.0.0')) '1.0.0'",
  "Assert-Equal (Sort-SemVer @()) ''"]),

("Sort-IPv4Addresses",
 ["Deduplicate IPv4 address strings and return them sorted in ascending numerical octet order,",
  "joined with commas."],
 "function Sort-IPv4Addresses {\n    param([string[]]$Addresses)",
 r"""    if ($null -eq $Addresses -or $Addresses.Count -eq 0) { return '' }
    $uniq = $Addresses | Select-Object -Unique
    $parsed = foreach ($ip in $uniq) {
        $o = $ip -split '\.'
        [pscustomobject]@{ A = [int]$o[0]; B = [int]$o[1]; C = [int]$o[2]; D = [int]$o[3]; Raw = $ip }
    }
    ($parsed | Sort-Object A, B, C, D | ForEach-Object { $_.Raw }) -join ','""",
 ["Assert-Equal (Sort-IPv4Addresses @('10.0.0.10','10.0.0.2','192.168.1.1','10.0.0.2','2.1.1.1')) '2.1.1.1,10.0.0.2,10.0.0.10,192.168.1.1'",
  "Assert-Equal (Sort-IPv4Addresses @('127.0.0.1')) '127.0.0.1'",
  "Assert-Equal (Sort-IPv4Addresses @('0.0.0.0','255.255.255.255','10.20.30.40')) '0.0.0.0,10.20.30.40,255.255.255.255'",
  "Assert-Equal (Sort-IPv4Addresses @()) ''"]),

("Add-CalendarDays",
 ["Given a fixed 'YYYY-MM-DD' DateText and signed integer Days, return the resulting 'YYYY-MM-DD'",
  "using invariant culture."],
 "function Add-CalendarDays {\n    param([string]$DateText, [int]$Days)",
 r"""    $dt = [datetime]::ParseExact($DateText, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
    $dt.AddDays($Days).ToString('yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)""",
 ["Assert-Equal (Add-CalendarDays '2024-02-28' 1) '2024-02-29'",
  "Assert-Equal (Add-CalendarDays '2023-02-28' 1) '2023-03-01'",
  "Assert-Equal (Add-CalendarDays '2024-01-01' -1) '2023-12-31'",
  "Assert-Equal (Add-CalendarDays '1999-12-31' 60) '2000-02-29'"]),

("Get-DaysBetween",
 ["Given two fixed 'YYYY-MM-DD' date strings, return the signed integer day difference",
  "(EndDate - StartDate)."],
 "function Get-DaysBetween {\n    param([string]$StartDate, [string]$EndDate)",
 r"""    $d1 = [datetime]::ParseExact($StartDate, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
    $d2 = [datetime]::ParseExact($EndDate, 'yyyy-MM-dd', [Globalization.CultureInfo]::InvariantCulture)
    [int]($d2 - $d1).TotalDays""",
 ["Assert-Equal (Get-DaysBetween '2024-02-28' '2024-03-01') 2",
  "Assert-Equal (Get-DaysBetween '2023-02-28' '2023-03-01') 1",
  "Assert-Equal (Get-DaysBetween '2025-05-10' '2025-05-01') -9",
  "Assert-Equal (Get-DaysBetween '2000-01-01' '2001-01-01') 366"]),

("Get-IniValue",
 ["Parse INI Text with [section] headers, '#' or ';' comments, and key = value lines.",
  "Return the value for (Section, Key) (last entry in section wins), or 'NOT_FOUND'."],
 "function Get-IniValue {\n    param([string]$Text, [string]$Section, [string]$Key)",
 r"""    $cur = ''; $found = $false; $val = ''
    if ($Text -ne '') {
        foreach ($raw in ($Text -split "\r?\n")) {
            $line = $raw.Trim()
            if ($line -eq '' -or $line.StartsWith('#') -or $line.StartsWith(';')) { continue }
            if ($line -match '^\[([^\]]+)\]$') {
                $cur = $Matches[1].Trim()
            } elseif ($cur -ceq $Section -and $line.Contains('=')) {
                $idx = $line.IndexOf('=')
                $k = $line.Substring(0, $idx).Trim()
                $v = $line.Substring($idx + 1).Trim()
                if ($k -ceq $Key) { $val = $v; $found = $true }
            }
        }
    }
    if ($found) { $val } else { 'NOT_FOUND' }""",
 ["$ini = \"; global`n[db]`nhost = 10.0.0.1`nport = 5432`n[app]`nhost = web local`n# end\"",
  "Assert-Equal (Get-IniValue $ini 'db' 'port') '5432'",
  "Assert-Equal (Get-IniValue $ini 'app' 'host') 'web local'",
  "Assert-Equal (Get-IniValue $ini 'db' 'missing') 'NOT_FOUND'",
  "Assert-Equal (Get-IniValue $ini 'other' 'host') 'NOT_FOUND'"]),

("Split-CsvLine",
 ["Parse a single CSV line supporting double-quoted fields containing commas and escaped '\"\"'",
  "quotes. Return parsed fields joined with '|' (empty input -> ''; trailing comma adds empty field)."],
 "function Split-CsvLine {\n    param([string]$Line)",
 r"""    if ($Line -eq '') { return '' }
    $fields = [System.Collections.Generic.List[string]]::new()
    $cur = [System.Text.StringBuilder]::new()
    $inq = $false
    for ($i = 0; $i -lt $Line.Length; $i++) {
        $ch = $Line[$i]
        if ($inq) {
            if ($ch -eq '"') {
                if (($i + 1) -lt $Line.Length -and $Line[$i + 1] -eq '"') {
                    [void]$cur.Append('"'); $i++
                } else { $inq = $false }
            } else { [void]$cur.Append($ch) }
        } else {
            if ($ch -eq '"') { $inq = $true }
            elseif ($ch -eq ',') { $fields.Add($cur.ToString()); [void]$cur.Clear() }
            else { [void]$cur.Append($ch) }
        }
    }
    $fields.Add($cur.ToString())
    $fields -join '|'""",
 ["Assert-Equal (Split-CsvLine 'a,\"b,c\",\"d\"\"e\",f') 'a|b,c|d\"e|f'",
  "Assert-Equal (Split-CsvLine 'x,,y,') 'x||y|'",
  "Assert-Equal (Split-CsvLine '\"hello, world\"') 'hello, world'",
  "Assert-Equal (Split-CsvLine '') ''"]),

("Get-HeaderValue",
 ["Parse raw HTTP header lines (stop at first blank line; case-insensitive header names; trim values;",
  "join duplicate headers with ', ' in order). Return the value for Name or '' if absent."],
 "function Get-HeaderValue {\n    param([string]$RawHeaders, [string]$Name)",
 r"""    $want = $Name.ToLowerInvariant()
    $vals = [System.Collections.Generic.List[string]]::new()
    if ($RawHeaders -ne '') {
        foreach ($line in ($RawHeaders -split "\r?\n")) {
            if ($line -eq '') { break }
            $idx = $line.IndexOf(':')
            if ($idx -lt 0) { continue }
            $k = $line.Substring(0, $idx).Trim().ToLowerInvariant()
            $v = $line.Substring($idx + 1).Trim()
            if ($k -eq $want) { $vals.Add($v) }
        }
    }
    $vals -join ', '""",
 ["$hdr = \"Content-Type: text/plain`nX-Tag: first`nx-tag:  second  `n`nX-Tag: body\"",
  "Assert-Equal (Get-HeaderValue $hdr 'content-type') 'text/plain'",
  "Assert-Equal (Get-HeaderValue $hdr 'X-TAG') 'first, second'",
  "Assert-Equal (Get-HeaderValue $hdr 'Missing') ''"]),

("Format-MarkdownTable",
 ["Header is a comma-separated header row; Rows are comma-separated data rows. Return a left-aligned",
  "Markdown table (lines joined by LF) with each column padded to its max cell width (minimum 3)",
  "and a separator row of dashes matching each column width."],
 "function Format-MarkdownTable {\n    param([string]$Header, [string[]]$Rows)",
 r"""    $all = [System.Collections.Generic.List[string[]]]::new()
    $all.Add(($Header -split ','))
    if ($null -ne $Rows) {
        foreach ($r in $Rows) { $all.Add(($r -split ',')) }
    }
    $ncols = ($all | ForEach-Object { $_.Count } | Measure-Object -Maximum).Maximum
    $widths = for ($c = 0; $c -lt $ncols; $c++) {
        $m = 3
        foreach ($row in $all) {
            if ($c -lt $row.Count -and $row[$c].Length -gt $m) { $m = $row[$c].Length }
        }
        $m
    }
    $lines = [System.Collections.Generic.List[string]]::new()
    for ($r = 0; $r -lt $all.Count; $r++) {
        $cells = for ($c = 0; $c -lt $ncols; $c++) {
            $txt = if ($c -lt $all[$r].Count) { $all[$r][$c] } else { '' }
            $txt.PadRight($widths[$c])
        }
        $lines.Add('| ' + ($cells -join ' | ') + ' |')
        if ($r -eq 0) {
            $seps = for ($c = 0; $c -lt $ncols; $c++) { '-' * $widths[$c] }
            $lines.Add('| ' + ($seps -join ' | ') + ' |')
        }
    }
    $lines -join "`n" """,
 ["$exp = \"| Name  | Age |`n| ----- | --- |`n| Ann   | 9   |`n| Bobby | 42  |\"",
  "Assert-Equal (Format-MarkdownTable 'Name,Age' @('Ann,9','Bobby,42')) $exp",
  "$exp2 = \"| A   | B   |`n| --- | --- |\"",
  "Assert-Equal (Format-MarkdownTable 'A,B' @()) $exp2",
  "$exp3 = \"| K   | Val    |`n| --- | ------ |`n| x   | hi you |\"",
  "Assert-Equal (Format-MarkdownTable 'K,Val' @('x,hi you')) $exp3"]),

("Format-WrappedText",
 ["Collapse whitespace to single spaces and greedily wrap Text to lines of max Width (>= 1), joined",
  "with LF. A single word longer than Width occupies its own line. Empty input returns ''."],
 "function Format-WrappedText {\n    param([string]$Text, [int]$Width)",
 r"""    $words = @($Text -split '\s+' | Where-Object { $_ -ne '' })
    if ($words.Count -eq 0) { return '' }
    $lines = [System.Collections.Generic.List[string]]::new()
    $cur = ''
    foreach ($w in $words) {
        if ($cur -eq '') { $cur = $w }
        elseif (($cur.Length + 1 + $w.Length) -le $Width) { $cur = "$cur $w" }
        else { $lines.Add($cur); $cur = $w }
    }
    $lines.Add($cur)
    $lines -join "`n" """,
 ["Assert-Equal (Format-WrappedText 'the quick brown fox jumps' 10) \"the quick`nbrown fox`njumps\"",
  "Assert-Equal (Format-WrappedText 'a superlongword b c' 5) \"a`nsuperlongword`nb c\"",
  "Assert-Equal (Format-WrappedText '  hi   there  ' 8) 'hi there'",
  "Assert-Equal (Format-WrappedText '' 10) ''"]),

("Expand-TemplateVars",
 ["Replace {{key}} placeholders in Template using Values hashtable in a single pass.",
  "Unknown placeholders remain intact, and replacement values containing {{other}} must NOT be",
  "recursively expanded."],
 "function Expand-TemplateVars {\n    param([string]$Template, [hashtable]$Values)",
 r"""    [regex]::Replace($Template, '\{\{([A-Za-z0-9_]+)\}\}', {
        param($m)
        $k = $m.Groups[1].Value
        if ($null -ne $Values -and $Values.ContainsKey($k)) { [string]$Values[$k] } else { $m.Value }
    })""",
 ["Assert-Equal (Expand-TemplateVars 'Hello {{name}}, {{unknown}}!' @{name='Ann Lee'}) 'Hello Ann Lee, {{unknown}}!'",
  "Assert-Equal (Expand-TemplateVars '{{a}} -> {{b}}' @{a='{{b}}'; b='DONE'}) '{{b}} -> DONE'",
  "Assert-Equal (Expand-TemplateVars 'plain text' @{a='1'}) 'plain text'",
  "Assert-Equal (Expand-TemplateVars '' @{a='1'}) ''"]),

("Invoke-WithRetry",
 ["Invoke scriptblock Action up to MaxAttempts (>= 1) times, passing the 1-based attempt number.",
  "On first call that does not throw, return 'ok:<attempt>:<result>'. If all attempts throw,",
  "return 'fail:<MaxAttempts>:<last exception message>'."],
 "function Invoke-WithRetry {\n    param([int]$MaxAttempts, [scriptblock]$Action)",
 r"""    $last = ''
    for ($i = 1; $i -le $MaxAttempts; $i++) {
        try {
            $res = & $Action $i
            return "ok:${i}:$res"
        } catch {
            $last = $_.Exception.Message
        }
    }
    "fail:${MaxAttempts}:$last" """,
 ["Assert-Equal (Invoke-WithRetry 5 { param($a) if ($a -lt 3) { throw 'not yet' }; 'done' }) 'ok:3:done'",
  "Assert-Equal (Invoke-WithRetry 2 { param($a) throw \"boom$a\" }) 'fail:2:boom2'",
  "Assert-Equal (Invoke-WithRetry 3 { param($a) 'instant' }) 'ok:1:instant'"]),

("Invoke-GuardedBatch",
 ["Execute each scriptblock in Steps inside try/catch, recording 'ok:<val>' or 'err:<msg>'.",
  "When StopOnError is $true, stop immediately after the first failing step. Join records with '|'."],
 "function Invoke-GuardedBatch {\n    param([scriptblock[]]$Steps, [bool]$StopOnError)",
 r"""    $out = [System.Collections.Generic.List[string]]::new()
    foreach ($s in $Steps) {
        try {
            $v = & $s
            $out.Add("ok:$v")
        } catch {
            $out.Add("err:$($_.Exception.Message)")
            if ($StopOnError) { break }
        }
    }
    $out -join '|'""",
 ["$steps = @({ 'a' }, { throw 'bad' }, { 'c' })",
  "Assert-Equal (Invoke-GuardedBatch $steps $false) 'ok:a|err:bad|ok:c'",
  "Assert-Equal (Invoke-GuardedBatch $steps $true) 'ok:a|err:bad'",
  "Assert-Equal (Invoke-GuardedBatch @({ 1 }, { 2 }) $true) 'ok:1|ok:2'",
  "Assert-Equal (Invoke-GuardedBatch @() $false) ''"]),

("ConvertTo-RunLength",
 ["Run-length encode consecutive identical characters in Text (non-digits) as '<char><count>'.",
  "ConvertTo-RunLength 'aaabbc' -> 'a3b2c1'"],
 "function ConvertTo-RunLength {\n    param([string]$Text)",
 r"""    if ($Text -eq '') { return '' }
    $sb = [System.Text.StringBuilder]::new()
    $prev = $Text[0]; $cnt = 1
    for ($i = 1; $i -lt $Text.Length; $i++) {
        if ($Text[$i] -ceq $prev) { $cnt++ }
        else { [void]$sb.Append($prev).Append($cnt); $prev = $Text[$i]; $cnt = 1 }
    }
    [void]$sb.Append($prev).Append($cnt)
    $sb.ToString()""",
 ["Assert-Equal (ConvertTo-RunLength 'aaabbc') 'a3b2c1'",
  "Assert-Equal (ConvertTo-RunLength 'aba') 'a1b1a1'",
  "Assert-Equal (ConvertTo-RunLength '   x') ' 3x1'",
  "Assert-Equal (ConvertTo-RunLength '') ''"]),

("ConvertFrom-RunLength",
 ["Decode a run-length string of '<non-digit char><positive int>' pairs (e.g. 'a3b12c1').",
  "Return 'invalid' on malformed input or count 0; '' on empty input."],
 "function ConvertFrom-RunLength {\n    param([string]$Text)",
 r"""    if ($Text -eq '') { return '' }
    $pos = 0
    $sb = [System.Text.StringBuilder]::new()
    $re = [regex]'\G([^0-9])([0-9]+)'
    while ($pos -lt $Text.Length) {
        $m = $re.Match($Text, $pos)
        if (-not $m.Success) { return 'invalid' }
        $cnt = [int]$m.Groups[2].Value
        if ($cnt -le 0) { return 'invalid' }
        [void]$sb.Append($m.Groups[1].Value[0], $cnt)
        $pos = $m.Index + $m.Length
    }
    $sb.ToString()""",
 ["Assert-Equal (ConvertFrom-RunLength 'a3b2c1') 'aaabbc'",
  "Assert-Equal (ConvertFrom-RunLength ' 2x10') '  xxxxxxxxxx'",
  "Assert-Equal (ConvertFrom-RunLength 'a0') 'invalid'",
  "Assert-Equal (ConvertFrom-RunLength '3a') 'invalid'",
  "Assert-Equal (ConvertFrom-RunLength '') ''"]),

("Test-BalancedBrackets",
 ["Using a stack, return $true if all '()', '[]', and '{}' brackets in Text are balanced",
  "(ignoring other characters), otherwise $false."],
 "function Test-BalancedBrackets {\n    param([string]$Text)",
 r"""    $stack = [System.Collections.Generic.Stack[char]]::new()
    $pairs = @{ ')' = '('; ']' = '['; '}' = '{' }
    foreach ($ch in $Text.ToCharArray()) {
        if ($ch -eq '(' -or $ch -eq '[' -or $ch -eq '{') {
            $stack.Push($ch)
        } elseif ($pairs.ContainsKey([string]$ch)) {
            if ($stack.Count -eq 0 -or [string]$stack.Pop() -ne $pairs[[string]$ch]) { return $false }
        }
    }
    return ($stack.Count -eq 0)""",
 ["Assert-Equal (Test-BalancedBrackets 'f(a[0] + {b: 1})') 'True'",
  "Assert-Equal (Test-BalancedBrackets '([)]') 'False'",
  "Assert-Equal (Test-BalancedBrackets '(()') 'False'",
  "Assert-Equal (Test-BalancedBrackets '') 'True'"]),

("Find-SortedIndex",
 ["Perform binary search for Target in strictly ascending integer array Numbers.",
  "Return the 0-based index if found, or -1 if absent."],
 "function Find-SortedIndex {\n    param([int[]]$Numbers, [int]$Target)",
 r"""    if ($null -eq $Numbers -or $Numbers.Count -eq 0) { return -1 }
    $lo = 0; $hi = $Numbers.Count - 1
    while ($lo -le $hi) {
        $mid = [math]::Floor(($lo + $hi) / 2)
        if ($Numbers[$mid] -eq $Target) { return [int]$mid }
        elseif ($Numbers[$mid] -lt $Target) { $lo = $mid + 1 }
        else { $hi = $mid - 1 }
    }
    return -1""",
 ["Assert-Equal (Find-SortedIndex @(-3,0,4,7,11,20) 7) 3",
  "Assert-Equal (Find-SortedIndex @(-3,0,4,7) -3) 0",
  "Assert-Equal (Find-SortedIndex @(1,3,7,9) 5) -1",
  "Assert-Equal (Find-SortedIndex @() 1) -1"]),

("Invoke-RpnEval",
 ["Evaluate space-separated Reverse Polish Notation expression Expr of integers and + - * /",
  "(integer division truncating toward zero). Return the integer result as a string, or 'error'",
  "on division by zero or malformed stack."],
 "function Invoke-RpnEval {\n    param([string]$Expr)",
 r"""    $toks = @($Expr -split '\s+' | Where-Object { $_ -ne '' })
    if ($toks.Count -eq 0) { return 'error' }
    $stack = [System.Collections.Generic.Stack[long]]::new()
    foreach ($t in $toks) {
        if ($t -in '+', '-', '*', '/') {
            if ($stack.Count -lt 2) { return 'error' }
            $b = $stack.Pop(); $a = $stack.Pop()
            if ($t -eq '/' -and $b -eq 0) { return 'error' }
            $r = switch ($t) {
                '+' { $a + $b }
                '-' { $a - $b }
                '*' { $a * $b }
                '/' { [long][math]::Truncate($a / $b) }
            }
            $stack.Push($r)
        } elseif ($t -match '^-?\d+$') {
            $stack.Push([long]$t)
        } else {
            return 'error'
        }
    }
    if ($stack.Count -ne 1) { return 'error' }
    [string]$stack.Pop()""",
 ["Assert-Equal (Invoke-RpnEval '3 4 + 2 *') '14'",
  "Assert-Equal (Invoke-RpnEval '-7 2 /') '-3'",
  "Assert-Equal (Invoke-RpnEval '5 0 /') 'error'",
  "Assert-Equal (Invoke-RpnEval '1 2 + +') 'error'",
  "Assert-Equal (Invoke-RpnEval '42') '42'"]),

("Merge-IntIntervals",
 ["Intervals are 'start-end' inclusive integer ranges (start <= end, possibly negative or unsorted).",
  "Merge overlapping intervals (next_start <= cur_end) and return sorted 'start-end' joined with ','."],
 "function Merge-IntIntervals {\n    param([string[]]$Intervals)",
 r"""    if ($null -eq $Intervals -or $Intervals.Count -eq 0) { return '' }
    $parsed = foreach ($item in $Intervals) {
        if ($item -match '^(-?\d+)-(-?\d+)$') {
            [pscustomobject]@{ S = [int]$Matches[1]; E = [int]$Matches[2] }
        }
    }
    $sorted = @($parsed | Sort-Object S, E)
    if ($sorted.Count -eq 0) { return '' }
    $out = [System.Collections.Generic.List[string]]::new()
    $cs = $sorted[0].S; $ce = $sorted[0].E
    for ($i = 1; $i -lt $sorted.Count; $i++) {
        if ($sorted[$i].S -le $ce) {
            if ($sorted[$i].E -gt $ce) { $ce = $sorted[$i].E }
        } else {
            $out.Add("$cs-$ce")
            $cs = $sorted[$i].S; $ce = $sorted[$i].E
        }
    }
    $out.Add("$cs-$ce")
    $out -join ','""",
 ["Assert-Equal (Merge-IntIntervals @('5-8','1-3','2-6','10-12')) '1-8,10-12'",
  "Assert-Equal (Merge-IntIntervals @('-5--1','-2-3','4-6')) '-5-3,4-6'",
  "Assert-Equal (Merge-IntIntervals @('7-7')) '7-7'",
  "Assert-Equal (Merge-IntIntervals @()) ''"]),

("Invoke-QueueSim",
 ["Process queue commands: ENQ:<val>, DEQ (pop and emit front or EMPTY), PEEK (emit front or EMPTY),",
  "SIZE (emit queue length). Return all emitted outputs joined with commas."],
 "function Invoke-QueueSim {\n    param([string[]]$Commands)",
 r"""    $q = [System.Collections.Generic.Queue[string]]::new()
    $out = [System.Collections.Generic.List[string]]::new()
    foreach ($cmd in $Commands) {
        if ($cmd.StartsWith('ENQ:', [StringComparison]::Ordinal)) {
            $q.Enqueue($cmd.Substring(4))
        } elseif ($cmd -eq 'DEQ') {
            if ($q.Count -eq 0) { $out.Add('EMPTY') } else { $out.Add($q.Dequeue()) }
        } elseif ($cmd -eq 'PEEK') {
            if ($q.Count -eq 0) { $out.Add('EMPTY') } else { $out.Add($q.Peek()) }
        } elseif ($cmd -eq 'SIZE') {
            $out.Add([string]$q.Count)
        }
    }
    $out -join ','""",
 ["Assert-Equal (Invoke-QueueSim @('ENQ:a','ENQ:b','PEEK','DEQ','SIZE','DEQ','DEQ')) 'a,a,1,b,EMPTY'",
  "Assert-Equal (Invoke-QueueSim @('PEEK','SIZE','ENQ:hi there','DEQ')) 'EMPTY,0,hi there'",
  "Assert-Equal (Invoke-QueueSim @('SIZE')) '0'",
  "Assert-Equal (Invoke-QueueSim @('ENQ:x')) ''"]),
]

SH_HELPER = r"""
export LC_ALL=C
set -e
check() {
    if [[ "$1" != "$2" ]]; then
        echo "FAIL: expected [$2] got [$1]" >&2
        exit 1
    fi
}
"""

SH_TASKS = [
("reverse_string",
 ["$1 is a string. Print it with its characters in reverse order.", "reverse_string abc -> cba"],
 "reverse_string() {",
 r"""    local s="$1" r="" i
    for ((i=${#s}-1; i>=0; i--)); do r+="${s:i:1}"; done
    echo "$r" """.rstrip(),
 ['check "$(reverse_string abc)" "cba"', 'check "$(reverse_string "")" ""', 'check "$(reverse_string "hello world")" "dlrow olleh"']),

("count_vowels",
 ["$1 is a string. Print how many vowels (a e i o u, any case) it contains.", "count_vowels 'Hello World' -> 3"],
 "count_vowels() {",
 r"""    local t="${1,,}"
    t="${t//[^aeiou]/}"
    echo "${#t}" """.rstrip(),
 ['check "$(count_vowels "Hello World")" "3"', 'check "$(count_vowels rhythm)" "0"', 'check "$(count_vowels AEIOU)" "5"']),

("is_palindrome",
 ["$1 is a string. Print yes when it reads the same both ways ignoring case and any",
  "non-alphanumeric characters, otherwise print no."],
 "is_palindrome() {",
 r"""    local c="${1,,}" r="" i
    c="${c//[^a-z0-9]/}"
    for ((i=${#c}-1; i>=0; i--)); do r+="${c:i:1}"; done
    if [[ "$c" == "$r" ]]; then echo yes; else echo no; fi""",
 ['check "$(is_palindrome "A man, a plan, a canal: Panama")" "yes"', 'check "$(is_palindrome hello)" "no"',
  'check "$(is_palindrome "Was it a car or a cat I saw")" "yes"']),

("sum_args",
 ["Arguments are integers. Print their sum (0 when there are none).", "sum_args 1 2 3 -> 6"],
 "sum_args() {",
 r"""    local s=0 n
    for n in "$@"; do s=$((s + n)); done
    echo "$s" """.rstrip(),
 ['check "$(sum_args 1 2 3)" "6"', 'check "$(sum_args)" "0"', 'check "$(sum_args 10 -4)" "6"']),

("fib",
 ["$1 is a count N >= 1. Print the first N Fibonacci numbers (0 1 1 2 ...) separated by single spaces.",
  "fib 5 -> 0 1 1 2 3"],
 "fib() {",
 r"""    local a=0 b=1 i out=()
    for ((i=0; i<$1; i++)); do
        out+=("$a")
        local t=$((a + b)); a=$b; b=$t
    done
    echo "${out[*]}" """.rstrip(),
 ['check "$(fib 5)" "0 1 1 2 3"', 'check "$(fib 1)" "0"', 'check "$(fib 10)" "0 1 1 2 3 5 8 13 21 34"']),

("factorial",
 ["$1 is an integer N >= 0. Print N!.", "factorial 5 -> 120"],
 "factorial() {",
 r"""    local r=1 i
    for ((i=2; i<=$1; i++)); do r=$((r * i)); done
    echo "$r" """.rstrip(),
 ['check "$(factorial 0)" "1"', 'check "$(factorial 5)" "120"', 'check "$(factorial 15)" "1307674368000"']),

("is_prime",
 ["$1 is an integer. Print true if it is prime, otherwise false."],
 "is_prime() {",
 r"""    local n=$1 i
    if (( n < 2 )); then echo false; return 0; fi
    for ((i=2; i*i<=n; i++)); do
        if (( n % i == 0 )); then echo false; return 0; fi
    done
    echo true""",
 ['check "$(is_prime 7)" "true"', 'check "$(is_prime 1)" "false"', 'check "$(is_prime 91)" "false"', 'check "$(is_prime 97)" "true"']),

("unique_sorted",
 ["Arguments are integers. Print the distinct values in ascending numeric order on one line,",
  "separated by single spaces.", "unique_sorted 3 1 3 2 -> 1 2 3"],
 "unique_sorted() {",
 r"""    printf '%s\n' "$@" | sort -nu | paste -sd' ' -""",
 ['check "$(unique_sorted 3 1 3 2)" "1 2 3"', 'check "$(unique_sorted 5 5 5)" "5"', 'check "$(unique_sorted 10 2 10 -1)" "-1 2 10"']),

("join_with",
 ["$1 is a separator, the remaining arguments are items. Print the items joined by the separator.",
  "join_with - a b c -> a-b-c"],
 "join_with() {",
 r"""    local sep="$1" out="" first=1 x
    shift
    for x in "$@"; do
        if (( first )); then out="$x"; first=0; else out+="$sep$x"; fi
    done
    echo "$out" """.rstrip(),
 ['check "$(join_with - a b c)" "a-b-c"', 'check "$(join_with , x)" "x"', 'check "$(join_with "" 1 2)" "12"']),

("word_count",
 ["$1 is a string. Print the number of whitespace-separated words in it.", "word_count '  the quick  fox ' -> 3"],
 "word_count() {",
 r"""    echo "$1" | wc -w | tr -d ' '""",
 ['check "$(word_count "  the quick  fox ")" "3"', 'check "$(word_count "")" "0"', 'check "$(word_count one)" "1"']),

("longest_word",
 ["$1 is a string. Print its longest whitespace-separated word; on a tie print the earliest one."],
 "longest_word() {",
 r"""    local w best=""
    for w in $1; do
        if (( ${#w} > ${#best} )); then best="$w"; fi
    done
    echo "$best" """.rstrip(),
 ['check "$(longest_word "aa bbb cc ddd")" "bbb"', 'check "$(longest_word a)" "a"', 'check "$(longest_word "xx yy")" "xx"']),

("to_upper",
 ["$1 is a string. Print it converted to upper case.", "to_upper 'hello 1' -> HELLO 1"],
 "to_upper() {",
 r"""    echo "${1^^}" """.rstrip(),
 ['check "$(to_upper "hello 1")" "HELLO 1"', 'check "$(to_upper ABC)" "ABC"', 'check "$(to_upper "")" ""']),

("char_freq",
 ["$1 is a lower-case string. Print 'c=count' for every distinct character, sorted by character",
  "and joined with commas.", "char_freq banana -> a=3,b=1,n=2"],
 "char_freq() {",
 r"""    printf '%s' "$1" | fold -w1 | sort | uniq -c | awk '{printf "%s%s=%s", sep, $2, $1; sep=","}'""",
 ['check "$(char_freq banana)" "a=3,b=1,n=2"', 'check "$(char_freq zz)" "z=2"', 'check "$(char_freq abc)" "a=1,b=1,c=1"']),

("min_max",
 ["Arguments are numbers. Print 'min,max'.", "min_max 3 9 -2 5 -> -2,9"],
 "min_max() {",
 r"""    printf '%s\n' "$@" | sort -n | awk 'NR==1{min=$1} {max=$1} END{print min "," max}'""",
 ['check "$(min_max 3 9 -2 5)" "-2,9"', 'check "$(min_max 4)" "4,4"', 'check "$(min_max 10 2)" "2,10"']),

("average",
 ["Arguments are numbers. Print their mean with exactly two decimals (use awk).", "average 1 2 2 -> 1.67"],
 "average() {",
 r"""    printf '%s\n' "$@" | awk '{s+=$1; n++} END{printf "%.2f\n", s/n}'""",
 ['check "$(average 1 2 2)" "1.67"', 'check "$(average 4 6)" "5.00"', 'check "$(average 7)" "7.00"']),

("filter_greater",
 ["$1 is a threshold; the remaining arguments are integers. Print those strictly greater than the",
  "threshold, in order, separated by single spaces.", "filter_greater 3 1 5 3 8 -> 5 8"],
 "filter_greater() {",
 r"""    local t="$1" x out=()
    shift
    for x in "$@"; do
        if (( x > t )); then out+=("$x"); fi
    done
    echo "${out[*]}" """.rstrip(),
 ['check "$(filter_greater 3 1 5 3 8)" "5 8"', 'check "$(filter_greater 9 1 2)" ""', 'check "$(filter_greater -1 -1 0 1)" "0 1"']),

("run_until_failure",
 ["Each argument is a shell command string. Run them in order in a child bash running with 'set -e' (using",
  "eval) and print how many of them succeeded before the first failure.",
  "run_until_failure true true false true -> 2"],
 "run_until_failure() {",
 r"""    local out
    out=$(bash -c 'set -e; for c in "$@"; do eval "$c"; echo done_marker; done' _ "$@") || true
    grep -c done_marker <<< "$out" || true""",
 ['check "$(run_until_failure true true false true)" "2"', 'check "$(run_until_failure false)" "0"',
  'check "$(run_until_failure true true)" "2"']),

("create_files",
 ["$1 is a directory (create it if needed) and $2 is a count N >= 1. Create files file1.txt .. fileN.txt",
  "in it, each holding one line, then print how many entries the directory contains."],
 "create_files() {",
 r"""    mkdir -p "$1"
    local i
    for ((i=1; i<=$2; i++)); do echo "line $i" > "$1/file$i.txt"; done
    ls "$1" | wc -l | tr -d ' '""",
 ['check "$(create_files cf1 4)" "4"', '[[ -f cf1/file3.txt ]]', 'check "$(cat cf1/file2.txt)" "line 2"',
  'check "$(create_files cf2 1)" "1"']),

("total_lines",
 ["$1 is a directory. Print the total number of lines across all *.txt files directly inside it."],
 "total_lines() {",
 r"""    cat "$1"/*.txt | wc -l | tr -d ' '""",
 ['mkdir tl', 'printf "1\\n2\\n3\\n" > tl/a.txt', 'printf "x\\ny\\n" > tl/b.txt', 'printf "ignored\\n" > tl/c.md',
  'check "$(total_lines tl)" "5"']),

("rename_ext",
 ["$1 is a directory, $2 the old extension and $3 the new one (both without dot). Rename every",
  "matching file, then print the names of all files in the directory in sorted order separated by spaces."],
 "rename_ext() {",
 r"""    local f
    for f in "$1"/*."$2"; do
        [[ -e "$f" ]] || continue
        mv "$f" "${f%.$2}.$3"
    done
    ls "$1" | tr '\n' ' ' | sed 's/ $//'""",
 ['mkdir re', 'touch re/a.txt re/b.txt re/c.log', 'check "$(rename_ext re txt md)" "a.md b.md c.log"',
  '[[ ! -e re/a.txt ]]']),

("largest_file",
 ["$1 is a directory. Print the name of the largest file in it."],
 "largest_file() {",
 r"""    ls -S "$1" | head -n 1""",
 ['mkdir lf', 'printf a > lf/small.txt', 'head -c 500 /dev/zero > lf/big.bin', 'head -c 50 /dev/zero > lf/mid.bin',
  'check "$(largest_file lf)" "big.bin"']),

("write_and_count",
 ["$1 is a file path; the remaining arguments are lines. Write each line to the file (one per line),",
  "then print the number of lines in the file."],
 "write_and_count() {",
 r"""    local f="$1"
    shift
    printf '%s\n' "$@" > "$f"
    wc -l < "$f" | tr -d ' '""",
 ['check "$(write_and_count w1.txt a b c)" "3"', 'check "$(write_and_count w2.txt only)" "1"',
  'check "$(head -n 2 w1.txt | tail -n 1)" "b"']),

("append_and_last",
 ["$1 is an existing file and $2 a line of text. Append the line to the file and print the last line",
  "of the file."],
 "append_and_last() {",
 r"""    echo "$2" >> "$1"
    tail -n 1 "$1" """.rstrip(),
 ['echo first > log.txt', 'check "$(append_and_last log.txt second)" "second"', 'check "$(wc -l < log.txt | tr -d " ")" "2"',
  'check "$(append_and_last log.txt third)" "third"']),

("count_by_ext",
 ["$1 is a directory. Count the files in it by extension and print 'ext=count' pairs sorted by",
  "extension and separated by spaces.", "count_by_ext d -> md=2 txt=3"],
 "count_by_ext() {",
 r"""    ls "$1" | sed 's/.*\.//' | sort | uniq -c | awk '{printf "%s%s=%s", sep, $2, $1; sep=" "}'""",
 ['mkdir ce', 'touch ce/a.txt ce/b.txt ce/c.txt ce/d.md ce/e.md', 'check "$(count_by_ext ce)" "md=2 txt=3"']),

("csv_column_sum",
 ["$1 is a CSV file with a header line and $2 the name of a numeric column. Print the sum of that",
  "column (awk -F,)."],
 "csv_column_sum() {",
 r"""    awk -F, -v c="$2" 'NR==1{for(i=1;i<=NF;i++) if($i==c) k=i; next} {s+=$k} END{print s+0}' "$1" """.rstrip(),
 ['printf "name,qty\\napple,3\\npear,4\\nfig,10\\n" > s.csv', 'check "$(csv_column_sum s.csv qty)" "17"',
  'printf "qty,id\\n5,1\\n6,2\\n" > t.csv', 'check "$(csv_column_sum t.csv qty)" "11"', 'check "$(csv_column_sum t.csv id)" "3"']),

("csv_department_members",
 ["$1 is a CSV file with header 'name,dept'. Print the names of the people in department $2, sorted,",
  "joined with commas."],
 "csv_department_members() {",
 r"""    awk -F, -v d="$2" 'NR>1 && $2==d {print $1}' "$1" | sort | paste -sd, -""",
 ['printf "name,dept\\nzed,ops\\namy,dev\\nbob,ops\\ncat,dev\\n" > d.csv', 'check "$(csv_department_members d.csv ops)" "bob,zed"',
  'check "$(csv_department_members d.csv dev)" "amy,cat"', 'check "$(csv_department_members d.csv hr)" ""']),

("json_get",
 ["$1 is a flat JSON object text whose values are strings, $2 a key. Print the value for the key",
  "(coreutils, sed, awk and grep only; jq is not available).", "json_get '{\"name\":\"bob\"}' name -> bob"],
 "json_get() {",
 r"""    echo "$1" | grep -o "\"$2\" *: *\"[^\"]*\"" | head -n 1 | sed 's/.*: *"\(.*\)"/\1/'""",
 ["check \"$(json_get '{\"name\":\"bob\",\"city\":\"Rome\"}' city)\" \"Rome\"",
  "check \"$(json_get '{\"a\": \"x y\", \"b\": \"z\"}' a)\" \"x y\""]),

("json_price_total",
 ["$1 is JSON text containing objects with numeric \"price\" fields. Print the sum of all prices",
  "(awk). json_price_total '[{\"price\":1.5},{\"price\":2}]' -> 3.5"],
 "json_price_total() {",
 r"""    echo "$1" | grep -o '"price" *: *[0-9.]*' | sed 's/.*: *//' | awk '{s+=$1} END{print s+0}'""",
 ["check \"$(json_price_total '[{\"price\":1.5},{\"price\":2},{\"price\":0.25}]')\" \"3.75\"",
  "check \"$(json_price_total '[{\"price\": 10, \"n\": \"a\"}]')\" \"10\"", "check \"$(json_price_total '[]')\" \"0\""]),

("json_keys",
 ["$1 is a flat JSON object text with string values. Print its keys sorted and joined with commas."],
 "json_keys() {",
 r"""    echo "$1" | grep -o '"[^"]*" *:' | sed 's/"\([^"]*\)" *:/\1/' | sort | paste -sd, -""",
 ["check \"$(json_keys '{\"b\":\"1\",\"a\":\"2\",\"c\":\"3\"}')\" \"a,b,c\"", "check \"$(json_keys '{\"only\": \"x\"}')\" \"only\""]),

("json_build",
 ["Arguments are key/value pairs (k1 v1 k2 v2 ...). Print a compact JSON object with string values.",
  "json_build a 1 b 2 -> {\"a\":\"1\",\"b\":\"2\"}"],
 "json_build() {",
 r"""    local out="{" first=1
    while (( $# >= 2 )); do
        if (( first )); then first=0; else out+=","; fi
        out+="\"$1\":\"$2\""
        shift 2
    done
    echo "$out}" """.rstrip(),
 ["check \"$(json_build a 1 b 2)\" '{\"a\":\"1\",\"b\":\"2\"}'", "check \"$(json_build k v)\" '{\"k\":\"v\"}'",
  "check \"$(json_build)\" '{}'"]),

("is_email",
 ["$1 is a string. Print true if it looks like an email address (local part of letters, digits and",
  "._%+-, an @, a domain, and an alphabetic suffix of 2+ letters after the last dot), else false.",
  "Use [[ =~ ]]."],
 "is_email() {",
 r"""    local re='^[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}$'
    if [[ "$1" =~ $re ]]; then echo true; else echo false; fi""",
 ['check "$(is_email a.b@example.com)" "true"', 'check "$(is_email no-at-sign.com)" "false"', 'check "$(is_email x@y.c)" "false"',
  'check "$(is_email me@sub.host.org)" "true"']),

("extract_digits",
 ["$1 is a string. Print all of its decimal digits concatenated in order.", "extract_digits a1b22c -> 122"],
 "extract_digits() {",
 r"""    echo "${1//[^0-9]/}" """.rstrip(),
 ['check "$(extract_digits a1b22c)" "122"', 'check "$(extract_digits none)" ""', 'check "$(extract_digits "tel: 555-0199")" "5550199"']),

("date_parts",
 ["$1 is YYYY-MM-DD. Print DD/MM/YYYY using a [[ =~ ]] match and BASH_REMATCH, or the word invalid",
  "when the text does not match exactly.", "date_parts 2024-03-15 -> 15/03/2024"],
 "date_parts() {",
 r"""    local re='^([0-9]{4})-([0-9]{2})-([0-9]{2})$'
    if [[ "$1" =~ $re ]]; then
        echo "${BASH_REMATCH[3]}/${BASH_REMATCH[2]}/${BASH_REMATCH[1]}"
    else
        echo invalid
    fi""",
 ['check "$(date_parts 2024-03-15)" "15/03/2024"', 'check "$(date_parts 15/03/2024)" "invalid"', 'check "$(date_parts 1999-12-31)" "31/12/1999"']),

("greeting",
 ["$1 is a name. Using a here-document print two lines: 'Hello, <name>!' and 'Welcome.'"],
 "greeting() {",
 "    cat <<EOF\nHello, $1!\nWelcome.\nEOF",
 ['check "$(greeting Ann)" $\'Hello, Ann!\\nWelcome.\'', 'check "$(greeting Bo)" $\'Hello, Bo!\\nWelcome.\'']),

("count_nonempty_lines",
 ["$1 is multi-line text. Print the number of lines that contain a non-whitespace character."],
 "count_nonempty_lines() {",
 r"""    grep -c '[^[:space:]]' <<< "$1" || true""",
 ['t=$\'alpha\\n\\n   \\nbeta\\ngamma\\n\'', 'check "$(count_nonempty_lines "$t")" "3"', 'check "$(count_nonempty_lines "")" "0"']),

("env_or_default",
 ["$1 is the NAME of an environment variable and $2 a default. Print the variable's value, or the",
  "default when it is unset or empty."],
 "env_or_default() {",
 r"""    local v="${!1}"
    echo "${v:-$2}" """.rstrip(),
 ['export ORRERY_SH_CASE=set-value', 'check "$(env_or_default ORRERY_SH_CASE fallback)" "set-value"', 'unset ORRERY_SH_CASE',
  'check "$(env_or_default ORRERY_SH_CASE fallback)" "fallback"']),

("child_sees_env",
 ["$1 is a value. Export it as ORRERY_VAL only for a child bash process, have that child print it,",
  "and do not leave ORRERY_VAL set in the current shell. Print what the child saw."],
 "child_sees_env() {",
 r"""    ( export ORRERY_VAL="$1"; bash -c 'echo "$ORRERY_VAL"' )""",
 ['check "$(child_sees_env hello)" "hello"', 'check "$(child_sees_env "two words")" "two words"',
  'check "${ORRERY_VAL:-unset}" "unset"']),

("safe_divide",
 ["$1 and $2 are integers. Print the integer quotient; when the division fails (zero divisor) print",
  "the word error instead, without aborting the script."],
 "safe_divide() {",
 r"""    local r
    if r=$( (echo $(( $1 / $2 ))) 2>/dev/null ); then echo "$r"; else echo error; fi""",
 ['check "$(safe_divide 10 2)" "5"', 'check "$(safe_divide 7 0)" "error"', 'check "$(safe_divide 9 4)" "2"']),

("exit_code_of",
 ["$1 is an integer. Run a child shell that exits with that code (bash -c \"exit N\") and print the",
  "exit code observed in $?. The script runs under set -e, so the failing child must not abort it."],
 "exit_code_of() {",
 r"""    local rc=0
    bash -c "exit $1" || rc=$?
    echo "$rc" """.rstrip(),
 ['check "$(exit_code_of 0)" "0"', 'check "$(exit_code_of 3)" "3"', 'check "$(exit_code_of 255)" "255"']),

("count_failures",
 ["Each argument is a shell command string. Run each in its own subshell (eval) and print how many of",
  "them exited non-zero. count_failures true false 'exit 2' true -> 2"],
 "count_failures() {",
 r"""    local c n=0
    for c in "$@"; do
        ( eval "$c" ) >/dev/null 2>&1 || n=$((n + 1))
    done
    echo "$n" """.rstrip(),
 ['check "$(count_failures true false "exit 2" true)" "2"', 'check "$(count_failures true true)" "0"',
  'check "$(count_failures false)" "1"']),

("trim_whitespace",
 ["$1 is a string. Print it with leading and trailing spaces and tabs removed, preserving internal whitespace.",
  "trim_whitespace '  hello   world  ' -> 'hello   world'"],
 "trim_whitespace() {",
 r"""    local s="$1"
    s="${s#"${s%%[![:blank:]]*}"}"
    s="${s%"${s##*[![:blank:]]}"}"
    printf '%s\n' "$s" """,
 ['check "$(trim_whitespace "  hello   world  ")" "hello   world"',
  'check "$(trim_whitespace $\'\\t  only\\t \')" "only"',
  'check "$(trim_whitespace "   ")" ""',
  'check "$(trim_whitespace "")" ""']),

("collapse_spaces",
 ["$1 is a string. Replace runs of spaces/tabs with a single space and trim both ends.",
  "collapse_spaces '  a   b\\tc  ' -> 'a b c'"],
 "collapse_spaces() {",
 r"""    printf '%s\n' "$1" | awk '{$1=$1; print}'""",
 ['check "$(collapse_spaces "  a   b   c  ")" "a b c"',
  'check "$(collapse_spaces $\'\\tfoo\\t\\tbar  baz\')" "foo bar baz"',
  'check "$(collapse_spaces "   ")" ""',
  'check "$(collapse_spaces "single")" "single"']),

("dedupe_preserve_order",
 ["Arguments are strings. Print the unique items in first-seen order, joined with commas.",
  "dedupe_preserve_order b a b c a -> b,a,c"],
 "dedupe_preserve_order() {",
 r"""    local -A seen=()
    local out=() x
    for x in "$@"; do
        if [[ -z "${seen[$x]+x}" ]]; then
            seen["$x"]=1
            out+=("$x")
        fi
    done
    local IFS=,
    printf '%s\n' "${out[*]}" """,
 ['check "$(dedupe_preserve_order b a b c a)" "b,a,c"',
  'check "$(dedupe_preserve_order "a b" "c" "a b")" "a b,c"',
  'check "$(dedupe_preserve_order only)" "only"',
  'check "$(dedupe_preserve_order)" ""']),

("repeat_string",
 ["$1 is a string, $2 is a count N >= 0, $3 is a separator. Print $1 repeated N times joined by $3.",
  "repeat_string ab 3 - -> ab-ab-ab"],
 "repeat_string() {",
 r"""    local s="$1" n="$2" sep="$3" out="" i
    for ((i=0; i<n; i++)); do
        if (( i > 0 )); then out+="$sep"; fi
        out+="$s"
    done
    printf '%s\n' "$out" """,
 ['check "$(repeat_string ab 3 -)" "ab-ab-ab"',
  'check "$(repeat_string "hi there" 2 ", ")" "hi there, hi there"',
  'check "$(repeat_string x 1 /)" "x"',
  'check "$(repeat_string x 0 -)" ""']),

("number_lines",
 ["$1 is multi-line text. Prefix each line with its 1-based line number followed by ': '.",
  "Empty input produces empty output."],
 "number_lines() {",
 r"""    if [[ -z "$1" ]]; then return 0; fi
    local i=1 line
    while IFS= read -r line; do
        printf '%d: %s\n' "$i" "$line"
        i=$((i + 1))
    done <<< "$1" """,
 ['check "$(number_lines $\'alpha\\nbeta\\ngamma\')" $\'1: alpha\\n2: beta\\n3: gamma\'',
  'check "$(number_lines "one line")" "1: one line"',
  'check "$(number_lines $\'a\\n\\nb\')" $\'1: a\\n2: \\n3: b\'',
  'check "$(number_lines "")" ""']),

("strip_comment_lines",
 ["$1 is multi-line text. Print only lines that are not blank and whose first non-whitespace character",
  "is not '#'."],
 "strip_comment_lines() {",
 r"""    if [[ -z "$1" ]]; then return 0; fi
    local line
    while IFS= read -r line; do
        if [[ "$line" =~ ^[[:space:]]*(#|$) ]]; then continue; fi
        printf '%s\n' "$line"
    done <<< "$1" """,
 ['t=$\'# header\\n\\nkey=1\\n  # indented\\nval=2 # inline\\n   \'',
  'check "$(strip_comment_lines "$t")" $\'key=1\\nval=2 # inline\'',
  'check "$(strip_comment_lines "# only comment")" ""',
  'check "$(strip_comment_lines "")" ""']),

("indent_lines",
 ["$1 is a non-negative integer N, $2 is multi-line text. Prefix every non-empty line with N spaces",
  "while leaving empty lines empty."],
 "indent_lines() {",
 r"""    local n="$1" text="$2" pad="" line
    if [[ -z "$text" ]]; then return 0; fi
    printf -v pad '%*s' "$n" ""
    while IFS= read -r line; do
        if [[ -z "$line" ]]; then
            printf '\n'
        else
            printf '%s%s\n' "$pad" "$line"
        fi
    done <<< "$text" """,
 ['check "$(indent_lines 2 $\'a\\n\\nb\')" $\'  a\\n\\n  b\'',
  'check "$(indent_lines 0 $\'x\\ny\')" $\'x\\ny\'',
  'check "$(indent_lines 4 "hello world")" "    hello world"',
  'check "$(indent_lines 3 "")" ""']),

("kv_get",
 ["$1 is multi-line 'key=value' text, $2 is a key, $3 is a default value. Print the value of the last",
  "entry matching $2 (values may contain '=' and spaces), or $3 if the key is absent."],
 "kv_get() {",
 r"""    local text="$1" want="$2" def="$3" found=0 val="" line k v
    if [[ -n "$text" ]]; then
        while IFS= read -r line; do
            [[ "$line" == *=* ]] || continue
            k="${line%%=*}"
            v="${line#*=}"
            if [[ "$k" == "$want" ]]; then
                val="$v"
                found=1
            fi
        done <<< "$text"
    fi
    if (( found )); then printf '%s\n' "$val"; else printf '%s\n' "$def"; fi""",
 ['cfg=$\'host=localhost\\nurl=http://a?x=1&y=2\\nmsg=hello world\\nhost=prod\'',
  'check "$(kv_get "$cfg" host fallback)" "prod"',
  'check "$(kv_get "$cfg" url fallback)" "http://a?x=1&y=2"',
  'check "$(kv_get "$cfg" msg fallback)" "hello world"',
  'check "$(kv_get "$cfg" missing fallback)" "fallback"']),

("extract_delim_col",
 ["$1 is a single-character delimiter, $2 is a 1-based column index, $3 is multi-line text.",
  "Print the requested column from each non-empty line, joined with commas."],
 "extract_delim_col() {",
 r"""    if [[ -z "$3" ]]; then return 0; fi
    printf '%s\n' "$3" | awk -F"$1" -v c="$2" 'NF>0 {printf "%s%s", sep, $c; sep=","} END{if (sep != "") print ""}'""",
 ['t=$\'root:x:0\\nbin:x:1\\ndaemon:x:2\'',
  'check "$(extract_delim_col : 1 "$t")" "root,bin,daemon"',
  'check "$(extract_delim_col : 3 "$t")" "0,1,2"',
  'check "$(extract_delim_col "|" 2 "a|hello world|c")" "hello world"',
  'check "$(extract_delim_col , 1 "")" ""']),

("clamp_int",
 ["$1 is an integer X, $2 is MIN, $3 is MAX (MIN <= MAX). Print X clamped to [MIN, MAX].",
  "clamp_int 15 0 10 -> 10"],
 "clamp_int() {",
 r"""    local x="$1" lo="$2" hi="$3"
    if (( x < lo )); then echo "$lo"
    elif (( x > hi )); then echo "$hi"
    else echo "$x"
    fi""",
 ['check "$(clamp_int 15 0 10)" "10"',
  'check "$(clamp_int -5 0 10)" "0"',
  'check "$(clamp_int 7 0 10)" "7"',
  'check "$(clamp_int -3 -10 -1)" "-3"']),

("format_duration",
 ["$1 is a non-negative integer number of seconds. Print it as HH:MM:SS with at least 2 digits",
  "per field. format_duration 3661 -> 01:01:01"],
 "format_duration() {",
 r"""    local s="$1" h m sec
    h=$((s / 3600))
    m=$(((s % 3600) / 60))
    sec=$((s % 60))
    printf '%02d:%02d:%02d\n' "$h" "$m" "$sec" """,
 ['check "$(format_duration 0)" "00:00:00"',
  'check "$(format_duration 3661)" "01:01:01"',
  'check "$(format_duration 59)" "00:00:59"',
  'check "$(format_duration 360000)" "100:00:00"']),

("format_thousands",
 ["$1 is a signed base-10 integer. Print it with comma thousand separators.",
  "format_thousands -1234567 -> -1,234,567"],
 "format_thousands() {",
 r"""    local s="$1" sign="" out="" len i rem
    if [[ "$s" == -* ]]; then sign="-"; s="${s#-}"; fi
    len=${#s}
    rem=$((len % 3))
    if (( rem > 0 )); then out="${s:0:rem}"; fi
    for ((i=rem; i<len; i+=3)); do
        if [[ -n "$out" ]]; then out+=","; fi
        out+="${s:i:3}"
    done
    printf '%s%s\n' "$sign" "$out" """,
 ['check "$(format_thousands 0)" "0"',
  'check "$(format_thousands 999)" "999"',
  'check "$(format_thousands 1000)" "1,000"',
  'check "$(format_thousands -1234567)" "-1,234,567"']),

("is_leap_year",
 ["$1 is a positive Gregorian year integer. Print true if it is a leap year, otherwise false."],
 "is_leap_year() {",
 r"""    local y=$((10#$1))
    if (( (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0) )); then
        echo true
    else
        echo false
    fi""",
 ['check "$(is_leap_year 2024)" "true"',
  'check "$(is_leap_year 1900)" "false"',
  'check "$(is_leap_year 2000)" "true"',
  'check "$(is_leap_year 2023)" "false"']),

("days_in_month",
 ["$1 is a fixed 'YYYY-MM' string. Print the number of days in that month, or 'invalid' if the",
  "format is wrong or the month is not 01..12."],
 "days_in_month() {",
 r"""    local re='^([0-9]{4})-([0-9]{2})$'
    if [[ ! "$1" =~ $re ]]; then echo invalid; return 0; fi
    local y=$((10#${BASH_REMATCH[1]})) m=$((10#${BASH_REMATCH[2]}))
    case "$m" in
        1|3|5|7|8|10|12) echo 31 ;;
        4|6|9|11) echo 30 ;;
        2)
            if (( (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0) )); then echo 29; else echo 28; fi
            ;;
        *) echo invalid ;;
    esac""",
 ['check "$(days_in_month 2024-02)" "29"',
  'check "$(days_in_month 2023-02)" "28"',
  'check "$(days_in_month 2024-04)" "30"',
  'check "$(days_in_month 2024-13)" "invalid"']),

("path_basename",
 ["$1 is a POSIX path string (pure string operation, no filesystem access). Print its basename,",
  "ignoring trailing slashes ('/' -> '/', '///' -> '/', '' -> '')."],
 "path_basename() {",
 r"""    local p="$1"
    if [[ -z "$p" ]]; then printf '\n'; return 0; fi
    while [[ "$p" == */ && "$p" != "/" ]]; do p="${p%/}"; done
    if [[ "$p" == "/" ]]; then echo "/"; return 0; fi
    printf '%s\n' "${p##*/}" """,
 ['check "$(path_basename "/usr/local/bin/sh")" "sh"',
  'check "$(path_basename "/var/log///")" "log"',
  'check "$(path_basename "///")" "/"',
  'check "$(path_basename "my file.txt")" "my file.txt"',
  'check "$(path_basename "")" ""']),

("path_dirname",
 ["$1 is a POSIX path string (pure string operation, no filesystem access). Print its directory name",
  "('/a/b/c' -> '/a/b', '/a' -> '/', 'file' -> '.', '/' -> '/', '' -> '.')."],
 "path_dirname() {",
 r"""    local p="$1"
    if [[ -z "$p" ]]; then echo "."; return 0; fi
    while [[ "$p" == */ && "$p" != "/" ]]; do p="${p%/}"; done
    if [[ "$p" == "/" ]]; then echo "/"; return 0; fi
    if [[ "$p" != */* ]]; then echo "."; return 0; fi
    p="${p%/*}"
    while [[ "$p" == */ && "$p" != "/" ]]; do p="${p%/}"; done
    printf '%s\n' "${p:-/}" """,
 ['check "$(path_dirname "/a/b/c")" "/a/b"',
  'check "$(path_dirname "/a/")" "/"',
  'check "$(path_dirname "file.txt")" "."',
  'check "$(path_dirname "/a//b/")" "/a"',
  'check "$(path_dirname "/")" "/"']),

("path_extension",
 ["$1 is a POSIX path string (pure string operation). Print its extension without the leading dot.",
  "Dotfiles without another dot (e.g. '.env', '/a/.bashrc') and files without a dot have empty extension."],
 "path_extension() {",
 r"""    local p="$1"
    while [[ "$p" == */ && "$p" != "/" ]]; do p="${p%/}"; done
    local base="${p##*/}"
    local stripped="${base#.}"
    if [[ "$stripped" == *.* ]]; then
        printf '%s\n' "${stripped##*.}"
    else
        printf '\n'
    fi""",
 ['check "$(path_extension "/tmp/archive.tar.gz")" "gz"',
  'check "$(path_extension "/home/u/.bashrc")" ""',
  'check "$(path_extension "/dir.v1/README")" ""',
  'check "$(path_extension ".config.json")" "json"']),

("is_valid_ident",
 ["$1 is a string. Print true if it is a valid ASCII identifier (starts with letter or '_', followed",
  "by letters, digits or '_'), otherwise print false."],
 "is_valid_ident() {",
 r"""    local re='^[A-Za-z_][A-Za-z0-9_]*$'
    if [[ "$1" =~ $re ]]; then echo true; else echo false; fi""",
 ['check "$(is_valid_ident _foo_1)" "true"',
  'check "$(is_valid_ident 1abc)" "false"',
  'check "$(is_valid_ident "a-b")" "false"',
  'check "$(is_valid_ident "")" "false"']),

("render_env_block",
 ["$1 is host, $2 is port, $3 is env name. Using a here-document, print three lines:",
  "HOST=<host>, PORT=<port>, ENV=<env>."],
 "render_env_block() {",
 "    cat <<EOF\nHOST=$1\nPORT=$2\nENV=$3\nEOF",
 ['check "$(render_env_block db.local 5432 prod)" $\'HOST=db.local\\nPORT=5432\\nENV=prod\'',
  'check "$(render_env_block 127.0.0.1 8080 dev)" $\'HOST=127.0.0.1\\nPORT=8080\\nENV=dev\'',
  'check "$(render_env_block "my host" 80 qa)" $\'HOST=my host\\nPORT=80\\nENV=qa\'']),

("check_positive_int",
 ["$1 is a string. Return exit code 0 if it is a base-10 integer strictly greater than 0, return 1",
  "if it is not a valid base-10 integer, and return 2 if it is an integer <= 0."],
 "check_positive_int() {",
 r"""    local re='^-?[0-9]+$'
    if [[ ! "$1" =~ $re ]]; then return 1; fi
    if [[ "$1" == -* ]]; then return 2; fi
    if (( 10#$1 <= 0 )); then return 2; fi
    return 0""",
 ['rc=0; check_positive_int 42 || rc=$?; check "$rc" "0"',
  'rc=0; check_positive_int 0 || rc=$?; check "$rc" "2"',
  'rc=0; check_positive_int -9 || rc=$?; check "$rc" "2"',
  'rc=0; check_positive_int abc || rc=$?; check "$rc" "1"',
  'rc=0; check_positive_int "" || rc=$?; check "$rc" "1"']),

("snake_to_camel",
 ["$1 is a snake_case identifier (may have leading, trailing, or repeated underscores). Print it",
  "converted to lowerCamelCase. snake_to_camel __foo_bar_baz -> fooBarBaz"],
 "snake_to_camel() {",
 r"""    local s="${1,,}" out="" first=1 part
    local IFS='_'
    local -a parts=()
    read -ra parts <<< "$s"
    for part in "${parts[@]}"; do
        [[ -z "$part" ]] && continue
        if (( first )); then
            out+="$part"
            first=0
        else
            out+="${part^}"
        fi
    done
    printf '%s\n' "$out" """,
 ['check "$(snake_to_camel __foo_bar_baz)" "fooBarBaz"',
  'check "$(snake_to_camel HTTP_STATUS_CODE)" "httpStatusCode"',
  'check "$(snake_to_camel single)" "single"',
  'check "$(snake_to_camel "___")" ""']),

("rotate_left",
 ["$1 is a non-negative integer K; remaining arguments are items. Rotate the items left by K",
  "positions and print them joined with commas (empty output if there are no items)."],
 "rotate_left() {",
 r"""    local k="$1"
    shift
    local n=$#
    if (( n == 0 )); then printf '\n'; return 0; fi
    local -a items=("$@")
    k=$((k % n))
    local -a out=("${items[@]:k}" "${items[@]:0:k}")
    local IFS=,
    printf '%s\n' "${out[*]}" """,
 ['check "$(rotate_left 2 a b c d e)" "c,d,e,a,b"',
  'check "$(rotate_left 7 a b c)" "b,c,a"',
  'check "$(rotate_left 0 "x y" z)" "x y,z"',
  'check "$(rotate_left 3)" ""']),

("chunk_items",
 ["$1 is chunk size K >= 1; remaining arguments are items. Group items into chunks of size K,",
  "joining items inside a chunk with ',' and chunks with '|'. chunk_items 2 a b c d e -> a,b|c,d|e"],
 "chunk_items() {",
 r"""    local k="$1"
    shift
    local -a items=("$@")
    local n=${#items[@]} i=0 out=""
    while (( i < n )); do
        local -a slice=("${items[@]:i:k}")
        local IFS=,
        local part="${slice[*]}"
        if [[ -n "$out" ]]; then out+="|"; fi
        out+="$part"
        i=$((i + k))
    done
    printf '%s\n' "$out" """,
 ['check "$(chunk_items 2 a b c d e)" "a,b|c,d|e"',
  'check "$(chunk_items 3 "a b" c)" "a b,c"',
  'check "$(chunk_items 1 x y)" "x|y"',
  'check "$(chunk_items 3)" ""']),

("dedupe_adjacent_lines",
 ["$1 is multi-line text. Collapse consecutive identical lines into a single line while preserving",
  "non-adjacent duplicates."],
 "dedupe_adjacent_lines() {",
 r"""    if [[ -z "$1" ]]; then return 0; fi
    local first=1 prev="" line
    while IFS= read -r line; do
        if (( first )) || [[ "$line" != "$prev" ]]; then
            printf '%s\n' "$line"
            prev="$line"
            first=0
        fi
    done <<< "$1" """,
 ['check "$(dedupe_adjacent_lines $\'a\\na\\nb\\na\\na\')" $\'a\\nb\\na\'',
  'check "$(dedupe_adjacent_lines $\'x y\\nx y\\nz\')" $\'x y\\nz\'',
  'check "$(dedupe_adjacent_lines "solo")" "solo"',
  'check "$(dedupe_adjacent_lines "")" ""']),

("word_freq_top",
 ["$1 is N >= 1 and $2 is text. Count ASCII alphanumeric words ([A-Za-z0-9]+) case-insensitively",
  "(lower-cased). Print the top N as 'word:count' sorted by count descending, ties by word ascending,",
  "joined with commas."],
 "word_freq_top() {",
 r"""    local n="$1" text="${2,,}"
    if [[ -z "$text" ]]; then printf '\n'; return 0; fi
    printf '%s\n' "$text" | grep -oE '[a-z0-9]+' | sort | uniq -c \
        | sort -k1,1nr -k2,2 | head -n "$n" \
        | awk '{printf "%s%s:%s", sep, $2, $1; sep=","} END{if (sep != "") print ""}'""",
 ['check "$(word_freq_top 2 "Cat dog cat! Bird dog, cat.")" "cat:3,dog:2"',
  'check "$(word_freq_top 3 "b a c a b")" "a:2,b:2,c:1"',
  'check "$(word_freq_top 5 "only")" "only:1"',
  'check "$(word_freq_top 3 "...")" ""']),

("parse_dotenv",
 ["$1 is multi-line .env text. Ignore blank lines and '#' comments, trim whitespace around key and",
  "value, strip one pair of matching surrounding single or double quotes from the value, and let the",
  "last assignment win on duplicate keys. Print sorted 'key=value' pairs joined with ';'."],
 "parse_dotenv() {",
 r"""    local -A map=()
    local line k v
    if [[ -n "$1" ]]; then
        while IFS= read -r line; do
            [[ "$line" =~ ^[[:space:]]*(#|$) ]] && continue
            [[ "$line" == *=* ]] || continue
            k="${line%%=*}"
            v="${line#*=}"
            k="${k#"${k%%[![:blank:]]*}"}"; k="${k%"${k##*[![:blank:]]}"}"
            v="${v#"${v%%[![:blank:]]*}"}"; v="${v%"${v##*[![:blank:]]}"}"
            if [[ ${#v} -ge 2 && ( ( "${v:0:1}" == '"' && "${v: -1}" == '"' ) || ( "${v:0:1}" == "'" && "${v: -1}" == "'" ) ) ]]; then
                v="${v:1:${#v}-2}"
            fi
            map["$k"]="$v"
        done <<< "$1"
    fi
    if (( ${#map[@]} == 0 )); then printf '\n'; return 0; fi
    local keys out="" first=1
    while IFS= read -r k; do
        if (( first )); then first=0; else out+=";"; fi
        out+="$k=${map[$k]}"
    done < <(printf '%s\n' "${!map[@]}" | sort)
    printf '%s\n' "$out" """,
 ['envtxt=$(printf \'%s\\n\' \'# comment\' \'B = "hello world"\' "A=\'1\'" \'B=override\' \'  C = plain  \')',
  'check "$(parse_dotenv "$envtxt")" "A=1;B=override;C=plain"',
  'check "$(parse_dotenv "MSG=\\"two words\\"")" "MSG=two words"',
  'check "$(parse_dotenv "# nothing here")" ""']),

("parse_query_string",
 ["$1 is a URL query string (optional leading '?'). Split on '&', ignore empty segments, decode '+'",
  "and '%20' to space, last value wins for duplicate keys. Print sorted 'k=v' pairs joined by ','."],
 "parse_query_string() {",
 r"""    local q="${1#\?}"
    if [[ -z "$q" ]]; then printf '\n'; return 0; fi
    local -A map=()
    local -a segs=()
    local IFS='&'
    read -ra segs <<< "$q"
    local seg k v
    for seg in "${segs[@]}"; do
        [[ -z "$seg" ]] && continue
        if [[ "$seg" == *=* ]]; then
            k="${seg%%=*}"; v="${seg#*=}"
        else
            k="$seg"; v=""
        fi
        k="${k//+/ }"; k="${k//%20/ }"
        v="${v//+/ }"; v="${v//%20/ }"
        map["$k"]="$v"
    done
    if (( ${#map[@]} == 0 )); then printf '\n'; return 0; fi
    local out="" first=1
    while IFS= read -r k; do
        if (( first )); then first=0; else out+=","; fi
        out+="$k=${map[$k]}"
    done < <(printf '%s\n' "${!map[@]}" | sort)
    printf '%s\n' "$out" """,
 ['check "$(parse_query_string "?b=hello+world&a=1&a=2")" "a=2,b=hello world"',
  'check "$(parse_query_string "name=Ann%20Lee&flag=")" "flag=,name=Ann Lee"',
  'check "$(parse_query_string "&&x=1&&")" "x=1"',
  'check "$(parse_query_string "?")" ""']),

("parse_log_counts",
 ["$1 is multi-line log text. Count lines starting with '[LEVEL] ' (where LEVEL is uppercase letters",
  "[A-Z]+), ignoring other lines. Print sorted 'LEVEL=count' pairs joined with commas."],
 "parse_log_counts() {",
 r"""    local -A counts=()
    local re='^\[([A-Z]+)\] ' line lvl
    if [[ -n "$1" ]]; then
        while IFS= read -r line; do
            if [[ "$line" =~ $re ]]; then
                lvl="${BASH_REMATCH[1]}"
                counts["$lvl"]=$(( ${counts[$lvl]:-0} + 1 ))
            fi
        done <<< "$1"
    fi
    if (( ${#counts[@]} == 0 )); then printf '\n'; return 0; fi
    local out="" first=1
    while IFS= read -r lvl; do
        if (( first )); then first=0; else out+=","; fi
        out+="$lvl=${counts[$lvl]}"
    done < <(printf '%s\n' "${!counts[@]}" | sort)
    printf '%s\n' "$out" """,
 ['logs=$\'[INFO] start\\n[WARN] slow\\nmalformed line\\n[INFO] done\\n[ERROR] fail\'',
  'check "$(parse_log_counts "$logs")" "ERROR=1,INFO=2,WARN=1"',
  'check "$(parse_log_counts "[DEBUG] only")" "DEBUG=1"',
  'check "$(parse_log_counts "no brackets here")" ""']),

("format_bytes",
 ["$1 is a non-negative integer byte count. Print '<n> B' when < 1024; otherwise divide by 1024",
  "up to KB, MB, or GB (base 1024) and print with 1 decimal place (e.g. 1536 -> '1.5 KB')."],
 "format_bytes() {",
 r"""    awk -v b="$1" 'BEGIN {
        if (b < 1024) { printf "%d B\n", b; exit }
        split("KB MB GB", u, " ")
        v = b / 1024.0
        i = 1
        while (v >= 1024.0 && i < 3) { v /= 1024.0; i++ }
        printf "%.1f %s\n", v, u[i]
    }'""",
 ['check "$(format_bytes 0)" "0 B"',
  'check "$(format_bytes 512)" "512 B"',
  'check "$(format_bytes 1536)" "1.5 KB"',
  'check "$(format_bytes 1048576)" "1.0 MB"',
  'check "$(format_bytes 1610612736)" "1.5 GB"']),

("dec_to_hex",
 ["$1 is a non-negative integer and $2 is a minimum width >= 1. Print $1 in uppercase hexadecimal",
  "zero-padded to at least width $2. dec_to_hex 255 4 -> 00FF"],
 "dec_to_hex() {",
 r"""    printf '%0*X\n' "$2" "$1" """,
 ['check "$(dec_to_hex 255 4)" "00FF"',
  'check "$(dec_to_hex 0 2)" "00"',
  'check "$(dec_to_hex 4096 2)" "1000"',
  'check "$(dec_to_hex 10 1)" "A"']),

("is_valid_date",
 ["$1 is a string. Print true if it is an exact 'YYYY-MM-DD' valid Gregorian calendar date",
  "(year >= 0001, valid month, valid day including leap years), otherwise false."],
 "is_valid_date() {",
 r"""    local re='^([0-9]{4})-([0-9]{2})-([0-9]{2})$'
    if [[ ! "$1" =~ $re ]]; then echo false; return 0; fi
    local y=$((10#${BASH_REMATCH[1]})) m=$((10#${BASH_REMATCH[2]})) d=$((10#${BASH_REMATCH[3]}))
    if (( y < 1 || m < 1 || m > 12 || d < 1 )); then echo false; return 0; fi
    local maxd=31
    case "$m" in
        4|6|9|11) maxd=30 ;;
        2)
            if (( (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0) )); then maxd=29; else maxd=28; fi
            ;;
    esac
    if (( d <= maxd )); then echo true; else echo false; fi""",
 ['check "$(is_valid_date 2024-02-29)" "true"',
  'check "$(is_valid_date 2023-02-29)" "false"',
  'check "$(is_valid_date 2024-04-31)" "false"',
  'check "$(is_valid_date 0000-01-01)" "false"',
  'check "$(is_valid_date 2024-1-5)" "false"']),

("date_quarter",
 ["$1 is a fixed 'YYYY-MM-DD' string. If it is a valid calendar date print 'YYYY-Q<1-4>',",
  "otherwise print 'invalid'. date_quarter 2025-10-01 -> 2025-Q4"],
 "date_quarter() {",
 r"""    local re='^([0-9]{4})-([0-9]{2})-([0-9]{2})$'
    if [[ ! "$1" =~ $re ]]; then echo invalid; return 0; fi
    local ys="${BASH_REMATCH[1]}" y=$((10#${BASH_REMATCH[1]})) m=$((10#${BASH_REMATCH[2]})) d=$((10#${BASH_REMATCH[3]}))
    if (( y < 1 || m < 1 || m > 12 || d < 1 )); then echo invalid; return 0; fi
    local maxd=31
    case "$m" in
        4|6|9|11) maxd=30 ;;
        2) if (( (y % 4 == 0 && y % 100 != 0) || (y % 400 == 0) )); then maxd=29; else maxd=28; fi ;;
    esac
    if (( d > maxd )); then echo invalid; return 0; fi
    local q=$(((m - 1) / 3 + 1))
    echo "${ys}-Q${q}" """,
 ['check "$(date_quarter 2025-01-15)" "2025-Q1"',
  'check "$(date_quarter 2025-10-01)" "2025-Q4"',
  'check "$(date_quarter 2024-06-30)" "2024-Q2"',
  'check "$(date_quarter 2023-02-29)" "invalid"']),

("normalize_posix_path",
 ["$1 is a POSIX path string (pure string op, no filesystem). Collapse repeated '/', resolve '.' and",
  "'..', never ascend above '/' for absolute paths, preserve needed '..' for relative paths, and",
  "return '.' for empty/current relative path."],
 "normalize_posix_path() {",
 r"""    local p="$1" abs=0
    if [[ "$p" == /* ]]; then abs=1; fi
    local -a parts=() stack=()
    local IFS='/'
    read -ra parts <<< "$p"
    local seg
    for seg in "${parts[@]}"; do
        if [[ -z "$seg" || "$seg" == "." ]]; then
            continue
        elif [[ "$seg" == ".." ]]; then
            if (( ${#stack[@]} > 0 )) && [[ "${stack[-1]}" != ".." ]]; then
                unset 'stack[-1]'
            elif (( ! abs )); then
                stack+=("..")
            fi
        else
            stack+=("$seg")
        fi
    done
    local joined="${stack[*]}"
    if (( abs )); then
        printf '/%s\n' "$joined"
    else
        printf '%s\n' "${joined:-.}"
    fi""",
 ['check "$(normalize_posix_path "/a/b/../c//./d")" "/a/c/d"',
  'check "$(normalize_posix_path "/../../etc/")" "/etc"',
  'check "$(normalize_posix_path "a/../../b")" "../b"',
  'check "$(normalize_posix_path "a/..")" "."',
  'check "$(normalize_posix_path "/")" "/"']),

("replace_path_prefix",
 ["$1 is a POSIX path, $2 is old prefix, $3 is new prefix (pure string op). Replace $2 with $3 only",
  "at a full path segment boundary; otherwise print $1 unchanged."],
 "replace_path_prefix() {",
 r"""    local p="$1" old="$2" new="$3"
    while [[ "$old" == */ && "$old" != "/" ]]; do old="${old%/}"; done
    while [[ "$new" == */ && "$new" != "/" ]]; do new="${new%/}"; done
    if [[ "$p" == "$old" ]]; then
        printf '%s\n' "$new"
    elif [[ "$old" == "/" && "$p" == /* ]]; then
        printf '%s%s\n' "$new" "$p"
    elif [[ "$p" == "$old"/* ]]; then
        printf '%s%s\n' "$new" "${p#"$old"}"
    else
        printf '%s\n' "$p"
    fi""",
 ['check "$(replace_path_prefix "/srv/app/bin/run" "/srv/app" "/opt/app")" "/opt/app/bin/run"',
  'check "$(replace_path_prefix "/srv/app2/bin" "/srv/app" "/opt/app")" "/srv/app2/bin"',
  'check "$(replace_path_prefix "/srv/app" "/srv/app/" "/opt/v2/")" "/opt/v2"',
  'check "$(replace_path_prefix "/srv/my app/file" "/srv/my app" "/var/data")" "/var/data/file"']),

("parse_cli_flags",
 ["Parse CLI arguments supporting --flag (value true), --key=value, --key value, and '--' (all",
  "following tokens are positional). Print 'opts:<sorted k=v,...>|pos:<p1,p2,...>'."],
 "parse_cli_flags() {",
 r"""    local -A opts=()
    local -a pos=()
    local end=0 tok k v
    while (( $# > 0 )); do
        tok="$1"; shift
        if (( end )); then
            pos+=("$tok")
        elif [[ "$tok" == "--" ]]; then
            end=1
        elif [[ "$tok" == --*=* ]]; then
            k="${tok#--}"; k="${k%%=*}"; v="${tok#*=}"
            opts["$k"]="$v"
        elif [[ "$tok" == --?* ]]; then
            k="${tok#--}"
            if (( $# > 0 )) && [[ "$1" != --* ]]; then
                opts["$k"]="$1"; shift
            else
                opts["$k"]="true"
            fi
        else
            pos+=("$tok")
        fi
    done
    local opt_str="" first=1
    if (( ${#opts[@]} > 0 )); then
        while IFS= read -r k; do
            if (( first )); then first=0; else opt_str+=","; fi
            opt_str+="$k=${opts[$k]}"
        done < <(printf '%s\n' "${!opts[@]}" | sort)
    fi
    local IFS=,
    printf 'opts:%s|pos:%s\n' "$opt_str" "${pos[*]}" """,
 ['check "$(parse_cli_flags --verbose --out=a.txt --dir /tmp file1 -- --notflag)" "opts:dir=/tmp,out=a.txt,verbose=true|pos:file1,--notflag"',
  'check "$(parse_cli_flags --msg "hello world" p1)" "opts:msg=hello world|pos:p1"',
  'check "$(parse_cli_flags a b)" "opts:|pos:a,b"',
  'check "$(parse_cli_flags)" "opts:|pos:"']),

("expand_short_flags",
 ["Arguments are CLI tokens. Expand combined short flags like '-abc' (2+ alnum chars after single '-')",
  "into '-a', '-b', '-c'. Leave '--long', '-', '-a', and non-flags unchanged; stop expanding after '--'.",
  "Print resulting tokens joined with '|'."],
 "expand_short_flags() {",
 r"""    local -a out=()
    local end=0 tok i re='^-[A-Za-z0-9]{2,}$'
    for tok in "$@"; do
        if (( end )); then
            out+=("$tok")
        elif [[ "$tok" == "--" ]]; then
            end=1
            out+=("$tok")
        elif [[ "$tok" =~ $re ]]; then
            for ((i=1; i<${#tok}; i++)); do
                out+=("-${tok:i:1}")
            done
        else
            out+=("$tok")
        fi
    done
    local IFS='|'
    printf '%s\n' "${out[*]}" """,
 ['check "$(expand_short_flags -abc --long -x file)" "-a|-b|-c|--long|-x|file"',
  'check "$(expand_short_flags -ab -- -cd)" "-a|-b|--|-cd"',
  'check "$(expand_short_flags - "a b")" "-|a b"',
  'check "$(expand_short_flags)" ""']),

("extract_hashtags",
 ["$1 is text. Extract all #tag tokens (word chars [A-Za-z0-9_]+ after '#', preceded by start of",
  "string or whitespace), lower-cased without '#', unique, sorted, joined with commas."],
 "extract_hashtags() {",
 r"""    local -A seen=()
    local -a words=()
    local w re='^#([A-Za-z0-9_]+)'
    read -ra words <<< "$1"
    for w in "${words[@]}"; do
        if [[ "$w" =~ $re ]]; then
            seen["${BASH_REMATCH[1],,}"]=1
        fi
    done
    if (( ${#seen[@]} == 0 )); then printf '\n'; return 0; fi
    printf '%s\n' "${!seen[@]}" | sort | paste -sd, -""",
 ['check "$(extract_hashtags "Hi #Bash and #dev_ops! Also #bash not#tag #2025.")" "2025,bash,dev_ops"',
  'check "$(extract_hashtags "#Solo")" "solo"',
  'check "$(extract_hashtags "no tags here #")" ""',
  'check "$(extract_hashtags "")" ""']),

("mask_except_last4",
 ["$1 is a string. Replace every ASCII digit with '*' except the last 4 digits, keeping all",
  "non-digit characters intact. If there are 4 or fewer digits, print $1 unchanged."],
 "mask_except_last4() {",
 r"""    local s="$1" total=0 i ch
    for ((i=0; i<${#s}; i++)); do
        ch="${s:i:1}"
        [[ "$ch" == [0-9] ]] && total=$((total + 1))
    done
    local to_mask=$((total - 4)) out=""
    for ((i=0; i<${#s}; i++)); do
        ch="${s:i:1}"
        if [[ "$ch" == [0-9] ]] && (( to_mask > 0 )); then
            out+="*"
            to_mask=$((to_mask - 1))
        else
            out+="$ch"
        fi
    done
    printf '%s\n' "$out" """,
 ['check "$(mask_except_last4 "4111-2222-3333-4444")" "****-****-****-4444"',
  'check "$(mask_except_last4 "acct 123456")" "acct **3456"',
  'check "$(mask_except_last4 "12-34")" "12-34"',
  'check "$(mask_except_last4 "")" ""']),

("tally_by_key",
 ["Arguments are 'key:int' items. Sum integer values per key using an associative array and print",
  "sorted 'key=sum' pairs joined with commas. tally_by_key a:3 b:2 a:-1 -> a=2,b=2"],
 "tally_by_key() {",
 r"""    local -A sums=()
    local item k v
    for item in "$@"; do
        k="${item%%:*}"
        v="${item#*:}"
        sums["$k"]=$(( ${sums[$k]:-0} + v ))
    done
    if (( ${#sums[@]} == 0 )); then printf '\n'; return 0; fi
    local out="" first=1
    while IFS= read -r k; do
        if (( first )); then first=0; else out+=","; fi
        out+="$k=${sums[$k]}"
    done < <(printf '%s\n' "${!sums[@]}" | sort)
    printf '%s\n' "$out" """,
 ['check "$(tally_by_key a:3 b:2 a:-1 c:5)" "a=2,b=2,c=5"',
  'check "$(tally_by_key "k 1:4" "k 1:-4")" "k 1=0"',
  'check "$(tally_by_key only:7)" "only=7"',
  'check "$(tally_by_key)" ""']),

("merge_kv_maps",
 ["$1 is a base comma-separated 'k=v' string and $2 is an override comma-separated 'k=v' string.",
  "Merge them so override wins on shared keys, and print sorted 'k=v' pairs joined with commas."],
 "merge_kv_maps() {",
 r"""    local -A map=()
    local src pair k v
    for src in "$1" "$2"; do
        [[ -z "$src" ]] && continue
        local -a parts=()
        local IFS=,
        read -ra parts <<< "$src"
        for pair in "${parts[@]}"; do
            [[ "$pair" == *=* ]] || continue
            k="${pair%%=*}"; v="${pair#*=}"
            map["$k"]="$v"
        done
    done
    if (( ${#map[@]} == 0 )); then printf '\n'; return 0; fi
    local out="" first=1
    while IFS= read -r k; do
        if (( first )); then first=0; else out+=","; fi
        out+="$k=${map[$k]}"
    done < <(printf '%s\n' "${!map[@]}" | sort)
    printf '%s\n' "$out" """,
 ['check "$(merge_kv_maps "b=1,a=2" "b=9,c=3")" "a=2,b=9,c=3"',
  'check "$(merge_kv_maps "" "x=hello world")" "x=hello world"',
  'check "$(merge_kv_maps "k=v" "")" "k=v"',
  'check "$(merge_kv_maps "" "")" ""']),

("sort_scores_with_ties",
 ["Arguments are 'name:score' items (integer score). Sort by score descending, breaking ties by",
  "name ascending (ASCII), and print joined with commas."],
 "sort_scores_with_ties() {",
 r"""    if (( $# == 0 )); then printf '\n'; return 0; fi
    printf '%s\n' "$@" | sort -t: -k2,2nr -k1,1 | paste -sd, -""",
 ['check "$(sort_scores_with_ties bob:10 amy:20 zed:10 cal:20)" "amy:20,cal:20,bob:10,zed:10"',
  'check "$(sort_scores_with_ties a:-5 b:0 c:-5)" "b:0,a:-5,c:-5"',
  'check "$(sort_scores_with_ties solo:1)" "solo:1"',
  'check "$(sort_scores_with_ties)" ""']),

("sort_semver",
 ["Arguments are semver strings MAJOR.MINOR.PATCH or MAJOR.MINOR.PATCH-PRERELEASE.",
  "Sort ascending (numeric major, minor, patch; prerelease sorts before final release of the same",
  "version; prereleases tie-break lexically) and print joined with commas."],
 "sort_semver() {",
 r"""    if (( $# == 0 )); then printf '\n'; return 0; fi
    local v base pre rel maj min pat
    for v in "$@"; do
        if [[ "$v" == *-* ]]; then
            base="${v%%-*}"; pre="${v#*-}"; rel=0
        else
            base="$v"; pre=""; rel=1
        fi
        IFS='.' read -r maj min pat <<< "$base"
        printf '%d\t%d\t%d\t%d\t%s\t%s\n' "$maj" "$min" "$pat" "$rel" "$pre" "$v"
    done | sort -t$'\t' -k1,1n -k2,2n -k3,3n -k4,4n -k5,5 | cut -f6 | paste -sd, -""",
 ['check "$(sort_semver 1.10.0 1.2.0 1.2.0-beta 1.2.0-alpha 0.9.9)" "0.9.9,1.2.0-alpha,1.2.0-beta,1.2.0,1.10.0"',
  'check "$(sort_semver 2.0.0 2.0.0-rc1)" "2.0.0-rc1,2.0.0"',
  'check "$(sort_semver 1.0.0)" "1.0.0"',
  'check "$(sort_semver)" ""']),

("sort_ipv4",
 ["Arguments are IPv4 addresses. Remove duplicates and print them sorted in ascending numerical",
  "octet order, joined with commas."],
 "sort_ipv4() {",
 r"""    if (( $# == 0 )); then printf '\n'; return 0; fi
    printf '%s\n' "$@" | sort -u -t. -k1,1n -k2,2n -k3,3n -k4,4n | paste -sd, -""",
 ['check "$(sort_ipv4 10.0.0.10 10.0.0.2 192.168.1.1 10.0.0.2 2.1.1.1)" "2.1.1.1,10.0.0.2,10.0.0.10,192.168.1.1"',
  'check "$(sort_ipv4 127.0.0.1)" "127.0.0.1"',
  'check "$(sort_ipv4 0.0.0.0 255.255.255.255 10.20.30.40)" "0.0.0.0,10.20.30.40,255.255.255.255"',
  'check "$(sort_ipv4)" ""']),

("date_add_days",
 ["$1 is a fixed 'YYYY-MM-DD' date and $2 is a signed integer N. Print the date N days later",
  "as 'YYYY-MM-DD' using exact Gregorian calendar arithmetic."],
 "date_add_days() {",
 r"""    local y m d n="$2"
    IFS='-' read -r y m d <<< "$1"
    y=$((10#$y)); m=$((10#$m)); d=$((10#$d))
    if (( m <= 2 )); then y=$((y - 1)); fi
    local era=$(( y >= 0 ? y / 400 : (y - 399) / 400 ))
    local yoe=$((y - era * 400))
    local mp=$(( m > 2 ? m - 3 : m + 9 ))
    local doy=$(((153 * mp + 2) / 5 + d - 1))
    local doe=$((yoe * 365 + yoe / 4 - yoe / 100 + doy))
    local z=$((era * 146097 + doe - 719468 + n))
    z=$((z + 719468))
    era=$(( z >= 0 ? z / 146097 : (z - 146096) / 146097 ))
    doe=$((z - era * 146097))
    yoe=$(((doe - doe / 1460 + doe / 36524 - doe / 146096) / 365))
    y=$((yoe + era * 400))
    doy=$((doe - (365 * yoe + yoe / 4 - yoe / 100)))
    mp=$(((5 * doy + 2) / 153))
    d=$((doy - (153 * mp + 2) / 5 + 1))
    m=$(( mp < 10 ? mp + 3 : mp - 9 ))
    if (( m <= 2 )); then y=$((y + 1)); fi
    printf '%04d-%02d-%02d\n' "$y" "$m" "$d" """,
 ['check "$(date_add_days 2024-02-28 1)" "2024-02-29"',
  'check "$(date_add_days 2023-02-28 1)" "2023-03-01"',
  'check "$(date_add_days 2024-01-01 -1)" "2023-12-31"',
  'check "$(date_add_days 1999-12-31 60)" "2000-02-29"']),

("days_between_dates",
 ["$1 and $2 are fixed 'YYYY-MM-DD' dates. Print the signed integer number of days ($2 - $1)",
  "using exact Gregorian calendar arithmetic."],
 "days_between_dates() {",
 r"""    local z1 z2 idx y m d era yoe mp doy doe
    for idx in 1 2; do
        IFS='-' read -r y m d <<< "${!idx}"
        y=$((10#$y)); m=$((10#$m)); d=$((10#$d))
        if (( m <= 2 )); then y=$((y - 1)); fi
        era=$(( y >= 0 ? y / 400 : (y - 399) / 400 ))
        yoe=$((y - era * 400))
        mp=$(( m > 2 ? m - 3 : m + 9 ))
        doy=$(((153 * mp + 2) / 5 + d - 1))
        doe=$((yoe * 365 + yoe / 4 - yoe / 100 + doy))
        if (( idx == 1 )); then z1=$((era * 146097 + doe - 719468)); else z2=$((era * 146097 + doe - 719468)); fi
    done
    echo $((z2 - z1))""",
 ['check "$(days_between_dates 2024-02-28 2024-03-01)" "2"',
  'check "$(days_between_dates 2023-02-28 2023-03-01)" "1"',
  'check "$(days_between_dates 2025-05-10 2025-05-01)" "-9"',
  'check "$(days_between_dates 2000-01-01 2001-01-01)" "366"']),

("parse_ini_lookup",
 ["$1 is INI text with [section] headers, '#' or ';' comments, and key = value lines.",
  "$2 is section name, $3 is key name. Print the value (last matching entry in that section wins),",
  "or 'NOT_FOUND' if missing."],
 "parse_ini_lookup() {",
 r"""    local text="$1" want_sec="$2" want_key="$3" cur="" found=0 val="" line k v
    local re_sec='^\[([^]]+)\]$'
    if [[ -n "$text" ]]; then
        while IFS= read -r line; do
            line="${line#"${line%%[![:blank:]]*}"}"
            line="${line%"${line##*[![:blank:]]}"}"
            [[ -z "$line" || "${line:0:1}" == "#" || "${line:0:1}" == ";" ]] && continue
            if [[ "$line" =~ $re_sec ]]; then
                cur="${BASH_REMATCH[1]}"
                cur="${cur#"${cur%%[![:blank:]]*}"}"
                cur="${cur%"${cur##*[![:blank:]]}"}"
            elif [[ "$line" == *=* && "$cur" == "$want_sec" ]]; then
                k="${line%%=*}"; v="${line#*=}"
                k="${k#"${k%%[![:blank:]]*}"}"; k="${k%"${k##*[![:blank:]]}"}"
                v="${v#"${v%%[![:blank:]]*}"}"; v="${v%"${v##*[![:blank:]]}"}"
                if [[ "$k" == "$want_key" ]]; then
                    val="$v"; found=1
                fi
            fi
        done <<< "$text"
    fi
    if (( found )); then printf '%s\n' "$val"; else echo "NOT_FOUND"; fi""",
 ['ini=$\'; global\\n[db]\\nhost = 10.0.0.1\\nport = 5432\\n[app]\\nhost = web local\\n# end\'',
  'check "$(parse_ini_lookup "$ini" db port)" "5432"',
  'check "$(parse_ini_lookup "$ini" app host)" "web local"',
  'check "$(parse_ini_lookup "$ini" db missing)" "NOT_FOUND"',
  'check "$(parse_ini_lookup "$ini" other host)" "NOT_FOUND"']),

("parse_csv_quoted",
 ["$1 is a single CSV line supporting double-quoted fields containing commas and escaped '\"\"' quotes.",
  "Print the parsed fields joined with '|' (empty input -> empty; trailing comma yields an empty final field)."],
 "parse_csv_quoted() {",
 r"""    local s="$1" len=${#1} i=0 inq=0 cur=""
    if (( len == 0 )); then printf '\n'; return 0; fi
    local -a fields=()
    while (( i < len )); do
        local ch="${s:i:1}"
        if (( inq )); then
            if [[ "$ch" == '"' ]]; then
                if (( i + 1 < len )) && [[ "${s:i+1:1}" == '"' ]]; then
                    cur+='"'
                    i=$((i + 2))
                    continue
                else
                    inq=0
                fi
            else
                cur+="$ch"
            fi
        else
            if [[ "$ch" == '"' ]]; then
                inq=1
            elif [[ "$ch" == ',' ]]; then
                fields+=("$cur")
                cur=""
            else
                cur+="$ch"
            fi
        fi
        i=$((i + 1))
    done
    fields+=("$cur")
    local IFS='|'
    printf '%s\n' "${fields[*]}" """,
 ['check "$(parse_csv_quoted \'a,"b,c","d""e",f\')" \'a|b,c|d"e|f\'',
  'check "$(parse_csv_quoted "x,,y,")" "x||y|"',
  'check "$(parse_csv_quoted \'"hello, world"\')" "hello, world"',
  'check "$(parse_csv_quoted "")" ""']),

("parse_http_headers",
 ["$1 is a raw HTTP header block (stops at the first blank line; header names are case-insensitive;",
  "values are trimmed; duplicate headers are joined with ', ' in order). $2 is a header name.",
  "Print its value or empty string if absent."],
 "parse_http_headers() {",
 r"""    local raw="$1" want="${2,,}" line k v out=""
    if [[ -n "$raw" ]]; then
        while IFS= read -r line; do
            line="${line%$'\r'}"
            [[ -z "$line" ]] && break
            [[ "$line" == *:* ]] || continue
            k="${line%%:*}"; v="${line#*:}"
            k="${k,,}"
            k="${k#"${k%%[![:blank:]]*}"}"; k="${k%"${k##*[![:blank:]]}"}"
            v="${v#"${v%%[![:blank:]]*}"}"; v="${v%"${v##*[![:blank:]]}"}"
            if [[ "$k" == "$want" ]]; then
                if [[ -n "$out" ]]; then out+=", "; fi
                out+="$v"
            fi
        done <<< "$raw"
    fi
    printf '%s\n' "$out" """,
 ['hdr=$\'Content-Type: text/plain\\nX-Tag: first\\nx-tag:  second  \\n\\nX-Tag: body\'',
  'check "$(parse_http_headers "$hdr" content-type)" "text/plain"',
  'check "$(parse_http_headers "$hdr" X-TAG)" "first, second"',
  'check "$(parse_http_headers "$hdr" Missing)" ""']),

("render_markdown_table",
 ["$1 is a comma-separated header row; remaining arguments are comma-separated data rows.",
  "Render a left-aligned Markdown table where each column is padded to its max cell width (minimum 3)",
  "and the separator row uses dashes matching each column width."],
 "render_markdown_table() {",
 r"""    local -a rows=("$@") widths=()
    local r i ncols=0
    for r in "${rows[@]}"; do
        local -a cells=()
        local IFS=,
        read -ra cells <<< "$r"
        if (( ${#cells[@]} > ncols )); then ncols=${#cells[@]}; fi
        for ((i=0; i<${#cells[@]}; i++)); do
            local w=${#cells[i]}
            if (( w < 3 )); then w=3; fi
            if (( w > ${widths[i]:-0} )); then widths[i]=$w; fi
        done
    done
    local idx
    for ((idx=0; idx<${#rows[@]}; idx++)); do
        local -a cells=()
        local IFS=,
        read -ra cells <<< "${rows[idx]}"
        local line="|"
        for ((i=0; i<ncols; i++)); do
            local cell="${cells[i]:-}"
            local pad=""
            printf -v pad '%-*s' "${widths[i]}" "$cell"
            line+=" $pad |"
        done
        printf '%s\n' "$line"
        if (( idx == 0 )); then
            local sep="|"
            for ((i=0; i<ncols; i++)); do
                local dashes=""
                printf -v dashes '%*s' "${widths[i]}" ""
                dashes="${dashes// /-}"
                sep+=" $dashes |"
            done
            printf '%s\n' "$sep"
        fi
    done""",
 ['expected=$\'| Name  | Age |\\n| ----- | --- |\\n| Ann   | 9   |\\n| Bobby | 42  |\'',
  'check "$(render_markdown_table "Name,Age" "Ann,9" "Bobby,42")" "$expected"',
  'exp2=$\'| A   | B   |\\n| --- | --- |\'',
  'check "$(render_markdown_table "A,B")" "$exp2"',
  'exp3=$\'| K   | Val    |\\n| --- | ------ |\\n| x   | hi you |\'',
  'check "$(render_markdown_table "K,Val" "x,hi you")" "$exp3"']),

("word_wrap",
 ["$1 is max line width W >= 1, $2 is text. Collapse whitespace to single spaces and greedily wrap",
  "words onto lines of length <= W (a single word longer than W occupies its own line)."],
 "word_wrap() {",
 r"""    local w="$1" text="$2"
    local -a words=()
    read -ra words <<< "$text"
    if (( ${#words[@]} == 0 )); then return 0; fi
    local cur="" word
    for word in "${words[@]}"; do
        if [[ -z "$cur" ]]; then
            cur="$word"
        elif (( ${#cur} + 1 + ${#word} <= w )); then
            cur+=" $word"
        else
            printf '%s\n' "$cur"
            cur="$word"
        fi
    done
    printf '%s\n' "$cur" """,
 ['check "$(word_wrap 10 "the quick brown fox jumps")" $\'the quick\\nbrown fox\\njumps\'',
  'check "$(word_wrap 5 "a superlongword b c")" $\'a\\nsuperlongword\\nb c\'',
  'check "$(word_wrap 8 "  hi   there  ")" "hi there"',
  'check "$(word_wrap 10 "")" ""']),

("render_template",
 ["$1 is a template containing {{key}} placeholders; remaining arguments are 'key=value' pairs.",
  "Perform a single-pass replacement: unknown placeholders stay intact, and replacement values",
  "containing {{other}} must NOT be expanded again."],
 "render_template() {",
 r"""    local tpl="$1"; shift
    local -A map=()
    local pair k v
    for pair in "$@"; do
        k="${pair%%=*}"; v="${pair#*=}"
        map["$k"]="$v"
    done
    local out="" rest="$tpl" re='\{\{([A-Za-z0-9_]+)\}\}'
    while [[ "$rest" =~ $re ]]; do
        local full="${BASH_REMATCH[0]}"
        local key="${BASH_REMATCH[1]}"
        local prefix="${rest%%"$full"*}"
        out+="$prefix"
        if [[ -n "${map[$key]+x}" ]]; then
            out+="${map[$key]}"
        else
            out+="$full"
        fi
        rest="${rest#*"$full"}"
    done
    out+="$rest"
    printf '%s\n' "$out" """,
 ['check "$(render_template "Hello {{name}}, {{unknown}}!" "name=Ann Lee")" "Hello Ann Lee, {{unknown}}!"',
  'check "$(render_template "{{a}} -> {{b}}" "a={{b}}" "b=DONE")" "{{b}} -> DONE"',
  'check "$(render_template "plain text" "a=1")" "plain text"',
  'check "$(render_template "" "a=1")" ""']),

("retry_command",
 ["$1 is max attempts N >= 1 and $2 is a shell command string. Run the command up to N times",
  "(without set -e aborting on failed attempts). On first exit 0 print 'ok:<attempt>'; if all N",
  "attempts fail print 'fail:<N>'."],
 "retry_command() {",
 r"""    local max="$1" cmd="$2" i
    for ((i=1; i<=max; i++)); do
        if ( eval "$cmd" ) >/dev/null 2>&1; then
            echo "ok:$i"
            return 0
        fi
    done
    echo "fail:$max" """,
 ['echo 0 > c.txt',
  'cmd=\'n=$(cat c.txt); n=$((n+1)); echo "$n" > c.txt; (( n >= 3 ))\'',
  'check "$(retry_command 5 "$cmd")" "ok:3"',
  'check "$(retry_command 2 "false")" "fail:2"',
  'check "$(retry_command 3 "true")" "ok:1"']),

("pipeline_status_report",
 ["$1, $2, $3 are shell command strings. Execute them as a 3-stage pipeline (eval \"$1\" | eval \"$2\"",
  "| eval \"$3\") without aborting under set -e, and print 'rc1,rc2,rc3' from PIPESTATUS."],
 "pipeline_status_report() {",
 r"""    local -a ps=()
    set +e
    eval "$1" | eval "$2" | eval "$3" >/dev/null 2>&1
    ps=("${PIPESTATUS[@]}")
    set -e
    echo "${ps[0]},${ps[1]},${ps[2]}" """,
 ['check "$(pipeline_status_report "printf a" "cat" "cat")" "0,0,0"',
  'check "$(pipeline_status_report "exit 3" "cat" "cat; exit 7")" "3,0,7"',
  'check "$(pipeline_status_report "printf hi" "grep -q nope" "cat")" "0,1,0"']),

("rle_encode",
 ["$1 is a string of non-digit characters. Run-length encode consecutive runs as '<char><count>'.",
  "rle_encode aaabbc -> a3b2c1"],
 "rle_encode() {",
 r"""    local s="$1" len=${#1}
    if (( len == 0 )); then printf '\n'; return 0; fi
    local out="" prev="${s:0:1}" cnt=1 i ch
    for ((i=1; i<len; i++)); do
        ch="${s:i:1}"
        if [[ "$ch" == "$prev" ]]; then
            cnt=$((cnt + 1))
        else
            out+="${prev}${cnt}"
            prev="$ch"
            cnt=1
        fi
    done
    out+="${prev}${cnt}"
    printf '%s\n' "$out" """,
 ['check "$(rle_encode aaabbc)" "a3b2c1"',
  'check "$(rle_encode aba)" "a1b1a1"',
  'check "$(rle_encode "   x")" " 3x1"',
  'check "$(rle_encode "")" ""']),

("rle_decode",
 ["$1 is a run-length string of '<non-digit char><positive int>' pairs (e.g. 'a3b12c1').",
  "Decode and print the expanded string; print 'invalid' on malformed input or count 0."],
 "rle_decode() {",
 r"""    local s="$1" out=""
    if [[ -z "$s" ]]; then printf '\n'; return 0; fi
    local re='^([^0-9])([0-9]+)(.*)$'
    while [[ -n "$s" ]]; do
        if [[ ! "$s" =~ $re ]]; then echo invalid; return 0; fi
        local ch="${BASH_REMATCH[1]}" cnt=$((10#${BASH_REMATCH[2]})) rest="${BASH_REMATCH[3]}"
        if (( cnt <= 0 )); then echo invalid; return 0; fi
        local i
        for ((i=0; i<cnt; i++)); do out+="$ch"; done
        s="$rest"
    done
    printf '%s\n' "$out" """,
 ['check "$(rle_decode a3b2c1)" "aaabbc"',
  'check "$(rle_decode " 2x10")" "  xxxxxxxxxx"',
  'check "$(rle_decode a0)" "invalid"',
  'check "$(rle_decode 3a)" "invalid"',
  'check "$(rle_decode "")" ""']),

("is_balanced_brackets",
 ["$1 is a string. Using a stack, check whether all '()', '[]', and '{}' brackets are properly",
  "balanced (ignoring other characters). Print true or false."],
 "is_balanced_brackets() {",
 r"""    local s="$1" i ch top
    local -a stack=()
    for ((i=0; i<${#s}; i++)); do
        ch="${s:i:1}"
        case "$ch" in
            '('|'['|'{') stack+=("$ch") ;;
            ')'|']'|'}')
                if (( ${#stack[@]} == 0 )); then echo false; return 0; fi
                top="${stack[-1]}"
                unset 'stack[-1]'
                if [[ "$ch" == ')' && "$top" != '(' ]] || [[ "$ch" == ']' && "$top" != '[' ]] || [[ "$ch" == '}' && "$top" != '{' ]]; then
                    echo false; return 0
                fi
                ;;
        esac
    done
    if (( ${#stack[@]} == 0 )); then echo true; else echo false; fi""",
 ['check "$(is_balanced_brackets "f(a[0] + {b: 1})")" "true"',
  'check "$(is_balanced_brackets "([)]")" "false"',
  'check "$(is_balanced_brackets "(()")" "false"',
  'check "$(is_balanced_brackets "")" "true"']),

("binary_search",
 ["$1 is a target integer; remaining arguments are strictly ascending integers.",
  "Perform binary search and print the 0-based index of target, or -1 if absent."],
 "binary_search() {",
 r"""    local target="$1"; shift
    local -a arr=("$@")
    local lo=0 hi=$(( ${#arr[@]} - 1 )) mid
    while (( lo <= hi )); do
        mid=$(((lo + hi) / 2))
        if (( arr[mid] == target )); then
            echo "$mid"; return 0
        elif (( arr[mid] < target )); then
            lo=$((mid + 1))
        else
            hi=$((mid - 1))
        fi
    done
    echo -1""",
 ['check "$(binary_search 7 -3 0 4 7 11 20)" "3"',
  'check "$(binary_search -3 -3 0 4 7)" "0"',
  'check "$(binary_search 5 1 3 7 9)" "-1"',
  'check "$(binary_search 1)" "-1"']),

("eval_rpn",
 ["$1 is a space-separated Reverse Polish Notation expression of integers and operators + - * /",
  "(integer division truncating toward zero). Print the integer result, or 'error' on division by",
  "zero or malformed stack."],
 "eval_rpn() {",
 r"""    local -a toks=() stack=()
    read -ra toks <<< "$1"
    if (( ${#toks[@]} == 0 )); then echo error; return 0; fi
    local tok a b res re='^-?[0-9]+$'
    for tok in "${toks[@]}"; do
        case "$tok" in
            +|-|\*|/)
                if (( ${#stack[@]} < 2 )); then echo error; return 0; fi
                b="${stack[-1]}"; unset 'stack[-1]'
                a="${stack[-1]}"; unset 'stack[-1]'
                if [[ "$tok" == "/" && "$b" == "0" ]]; then echo error; return 0; fi
                case "$tok" in
                    +) res=$((a + b)) ;;
                    -) res=$((a - b)) ;;
                    \*) res=$((a * b)) ;;
                    /) res=$((a / b)) ;;
                esac
                stack+=("$res")
                ;;
            *)
                if [[ ! "$tok" =~ $re ]]; then echo error; return 0; fi
                if [[ "$tok" == -* ]]; then
                    stack+=("$((-10#${tok#-}))")
                else
                    stack+=("$((10#$tok))")
                fi
                ;;
        esac
    done
    if (( ${#stack[@]} != 1 )); then echo error; return 0; fi
    echo "${stack[0]}" """,
 ['check "$(eval_rpn "3 4 + 2 *")" "14"',
  'check "$(eval_rpn "-7 2 /")" "-3"',
  'check "$(eval_rpn "5 0 /")" "error"',
  'check "$(eval_rpn "1 2 + +")" "error"',
  'check "$(eval_rpn "42")" "42"']),

("merge_intervals",
 ["Arguments are 'start-end' inclusive integer intervals (start <= end, possibly negative or unsorted).",
  "Merge overlapping intervals (next_start <= cur_end) and print sorted 'start-end' joined with commas."],
 "merge_intervals() {",
 r"""    if (( $# == 0 )); then printf '\n'; return 0; fi
    local item s e
    local -a sorted=()
    while IFS= read -r item; do
        sorted+=("$item")
    done < <(
        for item in "$@"; do
            if [[ "$item" =~ ^(-?[0-9]+)-(-?[0-9]+)$ ]]; then
                printf '%d\t%d\n' "${BASH_REMATCH[1]}" "${BASH_REMATCH[2]}"
            fi
        done | sort -t$'\t' -k1,1n -k2,2n
    )
    local cur_s="" cur_e="" out=""
    for item in "${sorted[@]}"; do
        IFS=$'\t' read -r s e <<< "$item"
        if [[ -z "$cur_s" ]]; then
            cur_s="$s"; cur_e="$e"
        elif (( s <= cur_e )); then
            if (( e > cur_e )); then cur_e="$e"; fi
        else
            if [[ -n "$out" ]]; then out+=","; fi
            out+="${cur_s}-${cur_e}"
            cur_s="$s"; cur_e="$e"
        fi
    done
    if [[ -n "$cur_s" ]]; then
        if [[ -n "$out" ]]; then out+=","; fi
        out+="${cur_s}-${cur_e}"
    fi
    printf '%s\n' "$out" """,
 ['check "$(merge_intervals 5-8 1-3 2-6 10-12)" "1-8,10-12"',
  'check "$(merge_intervals -5--1 -2-3 4-6)" "-5-3,4-6"',
  'check "$(merge_intervals 7-7)" "7-7"',
  'check "$(merge_intervals)" ""']),

("queue_sim",
 ["Arguments are queue commands: ENQ:<val>, DEQ (pop and emit front or EMPTY), PEEK (emit front or",
  "EMPTY), SIZE (emit queue length). Print all emitted outputs joined with commas."],
 "queue_sim() {",
 r"""    local -a q=() out=()
    local cmd
    for cmd in "$@"; do
        case "$cmd" in
            ENQ:*) q+=("${cmd#ENQ:}") ;;
            DEQ)
                if (( ${#q[@]} == 0 )); then
                    out+=("EMPTY")
                else
                    out+=("${q[0]}")
                    q=("${q[@]:1}")
                fi
                ;;
            PEEK)
                if (( ${#q[@]} == 0 )); then out+=("EMPTY"); else out+=("${q[0]}"); fi
                ;;
            SIZE) out+=("${#q[@]}") ;;
        esac
    done
    local IFS=,
    printf '%s\n' "${out[*]}" """,
 ['check "$(queue_sim ENQ:a ENQ:b PEEK DEQ SIZE DEQ DEQ)" "a,a,1,b,EMPTY"',
  'check "$(queue_sim PEEK SIZE "ENQ:hi there" DEQ)" "EMPTY,0,hi there"',
  'check "$(queue_sim SIZE)" "0"',
  'check "$(queue_sim ENQ:x)" ""']),
]


def build(tasks, language: str, header: str, helper: str, prefix: str):
    rows = []
    for name, doc, sig, body, tests in tasks:
        comment = "".join(f"{prefix}{line}\n" for line in doc)
        prompt = header + comment + sig + "\n"
        test_text = "}\n" + helper + "\n".join(tests) + "\n"
        rows.append({"name": f"{language}_suite_{len(rows):02d}_{name}", "language": language, "prompt": prompt,
                     "tests": test_text, "stop_tokens": ["\n}"], "canonical": body})
    return rows


def main() -> None:
    if len(PS_TASKS) != 100 or len(SH_TASKS) != 100:
        raise ValueError("expected exactly 100 tasks in each shell suite")
    ps = build(PS_TASKS, "ps1", "", PS_HELPER, "# ")
    sh = build(SH_TASKS, "sh", "#!/bin/bash\n", SH_HELPER, "# ")
    for fname, rows in (("powershell_suite.jsonl", ps), ("bash_suite.jsonl", sh)):
        with open(HERE / fname, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {fname}: {len(rows)} tasks")


if __name__ == "__main__":
    main()
