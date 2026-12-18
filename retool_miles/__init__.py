"""ReTool (MRPD protocol) as a miles plugin.

Modules:
    protocol       prompt / observation rendering and action parsing, identical to MRPD's ReTool
    sandbox        stateful Python sandbox (MRPD semantics, non-blocking subprocesses)
    generate_retool  the multi-turn generate function for --custom-generate-function-path
    reward         strict \\boxed{} +1/-1 outcome reward for --custom-rm-path
"""
