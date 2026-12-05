"""Generate powershell_suite.jsonl and bash_suite.jsonl (40 original tasks each, MultiPL-E shaped).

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

PS_HELPER = r"""
function Assert-Equal {
    param($Actual, $Expected)
    if ("$Actual" -ne "$Expected") {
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
    if len(PS_TASKS) != 40 or len(SH_TASKS) != 40:
        raise ValueError("expected exactly 40 tasks in each shell suite")
    ps = build(PS_TASKS, "ps1", "", PS_HELPER, "# ")
    sh = build(SH_TASKS, "sh", "#!/bin/bash\n", SH_HELPER, "# ")
    for fname, rows in (("powershell_suite.jsonl", ps), ("bash_suite.jsonl", sh)):
        with open(HERE / fname, "w", encoding="utf-8", newline="\n") as f:
            for r in rows:
                f.write(json.dumps(r, ensure_ascii=False) + "\n")
        print(f"wrote {fname}: {len(rows)} tasks")


if __name__ == "__main__":
    main()
