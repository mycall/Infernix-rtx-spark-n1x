#Requires -Version 7.2
[CmdletBinding()]
param([Parameter(Mandatory)][string]$Root, [Parameter(Mandatory)][string]$Model,
      [Parameter(Mandatory)][string]$OutDir)
$ErrorActionPreference = 'Stop'
if (!([uri]$Root).IsLoopback) { throw 'The smoke test requires a local server.' }
if ((Invoke-RestMethod "$Root/v1/models").data.id -cnotcontains $Model) { throw 'Unexpected model id.' }
$uri = "$Root/v1/chat/completions"
function Invoke-ChatProbe($Body) {
    $data = @{model=$Model; temperature=0; max_tokens=1024; reasoning_effort='high'} + $Body
    Invoke-RestMethod $uri -Method Post -ContentType 'application/json' -TimeoutSec 180 -Body ($data | ConvertTo-Json -Depth 16)
}
$messages = @(@{role='user';content='Reply with the single word BLUE.'})
$plain = Invoke-ChatProbe @{messages=$messages}
if ($plain.choices[0].message.content.Trim() -cne 'BLUE') { throw 'Unexpected non-streaming reply.' }
$stream = Invoke-ChatProbe @{messages=$messages; stream=$true}
if (!$stream.Contains('data: [DONE]') -or !$stream.Contains('BLUE')) { throw 'Incomplete streaming reply.' }
$tool = @{type='function';function=@{name='lookup';description='Read the value of a key.'
    parameters=@{type='object';properties=@{key=@{type='string'}};required=@('key')}}}
$history = @(@{role='user';content='Call lookup for key sky. Reply with only the value it returns.'})
$call = Invoke-ChatProbe @{messages=$history;tools=@($tool);tool_choice='required'}
$message = $call.choices[0].message
$fn = $message.tool_calls[0]
if ($fn.function.name -cne 'lookup' -or ($fn.function.arguments | ConvertFrom-Json).key -cne 'sky') {
    throw 'Tool call or arguments differ from the request.'
}
$history += @($message,@{role='tool';tool_call_id=$fn.id;content='AZURE'})
$answer = Invoke-ChatProbe @{messages=$history;tools=@($tool)}
if ($answer.choices[0].message.content.Trim() -cne 'AZURE') { throw 'Tool follow-up failed.' }
# Interrupt a live stream and check that the next request can use the server.
$client = [Net.Http.HttpClient]::new()
$request = [Net.Http.HttpRequestMessage]::new([Net.Http.HttpMethod]::Post, $uri)
$response = $null
try {
    $body = @{model=$Model;stream=$true;max_tokens=2048;temperature=0;reasoning_effort='high'
        messages=@(@{role='user';content='List the integers from 1 through 1000, one per line.'})}
    $request.Content = [Net.Http.StringContent]::new(($body | ConvertTo-Json -Depth 8), [Text.Encoding]::UTF8, 'application/json')
    $response = $client.Send($request, [Net.Http.HttpCompletionOption]::ResponseHeadersRead)
    $null = $response.EnsureSuccessStatusCode()
    $reader = [IO.StreamReader]::new($response.Content.ReadAsStream())
    $first = $reader.ReadLineAsync().WaitAsync([timespan]::FromSeconds(90)).GetAwaiter().GetResult()
    if ($first -notlike 'data: {*') { throw 'No initial streaming event to cancel.' }
} finally {
    if ($response) { $response.Dispose() }
    $request.Dispose()
    $client.Dispose()
}
# JPEG via the Windows image codec. The minimal native FFmpeg build can omit PNG.
Add-Type -AssemblyName System.Drawing
$image = [Drawing.Bitmap]::new(224,224)
$graphics = [Drawing.Graphics]::FromImage($image)
$buffer = [IO.MemoryStream]::new()
try {
    $graphics.Clear([Drawing.Color]::Red)
    $image.Save($buffer,[Drawing.Imaging.ImageFormat]::Jpeg)
    $jpeg = [Convert]::ToBase64String($buffer.ToArray())
} finally {
    $graphics.Dispose()
    $image.Dispose()
    $buffer.Dispose()
}
$parts = @(@{type='text';text='Name the color of this solid square. Answer with just one uppercase word.'},
    @{type='image_url';image_url=@{url="data:image/jpeg;base64,$jpeg"}})
$vision = Invoke-ChatProbe @{messages=@(@{role='user';content=$parts})}
if ($vision.choices[0].message.content.Trim() -cne 'RED') { throw 'Unexpected image response.' }
@{model=$Model;chat=$true;stream=$true;tool=$true;followup=$true;disconnect=$true;image=$true
    usage=$plain.usage;timings=$plain.timings} |
    ConvertTo-Json -Depth 8 | Set-Content "$OutDir/smoke.json"
