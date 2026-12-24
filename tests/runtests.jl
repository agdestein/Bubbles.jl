# All checks, in parallel processes: julia --project tests/runtests.jl
files = ["test_SH_point.jl", "test_multigrid.jl", "test_kernels.jl", "test_step.jl", "test_developed.jl", "test_fixes.jl"]
results = asyncmap(files) do f
    out = IOBuffer()
    cmd = `$(Base.julia_cmd()) -t 4 --project=$(dirname(@__DIR__)) $(joinpath(@__DIR__, f))`
    ok = success(pipeline(cmd; stdout = out, stderr = out))
    text = String(take!(out))
    println("== $f: ", ok ? "passed" : "FAILED", "\n", ok ? join(last(split(strip(text), "\n"), 2), "\n") : text)
    ok
end
all(results) || exit(1)
