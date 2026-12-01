#:property TargetFramework=net11.0-windows10.0.19041.0
#:property PlatformTarget=ARM64
#:property PublishAot=false
#:package Microsoft.WSL.Containers@3.0.5

using Microsoft.WSL.Containers;

// The parent owns the input pipe. EOF releases the session, including on parent exit.
var settings = new SessionSettings(args[0], args[1])
{
    CpuCount = (uint)Environment.ProcessorCount,
    MemorySizeInMB = uint.Parse(args[2]),
    EnableGpu = true,
    VhdRequirements = new VhdOptions(string.Empty, 256UL << 30, VhdType.Dynamic),
};
using var session = new Session(settings);
session.Start();
try
{
    Console.WriteLine("READY");
    Console.Out.Flush();
    Console.ReadLine();
}
finally
{
    session.Terminate();
}
