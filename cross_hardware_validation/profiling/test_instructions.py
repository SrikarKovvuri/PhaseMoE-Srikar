from cross_hardware_validation.profiling.instructions import pt_instructions, sass_instructions


def test_static_opcodes():
    s = pt_instructions("""
    mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 {%f1},
    @%p3 cp.async.cg.shared.global [%r0], [%rd1], 16;
    ld.global.v4.b32 {%r7}, [%rd5];
    // wgmma.example is not an instruction
    """)
    assert len(s["counts"]) == 3
    assert s["counts"]["cp.async.cg.shared.global"] == 1
    asm = sass_instructions(" /*0250*/ @!P0 LDGSTS.E.BYPASS.128 [R3], [R2.64] ;")
    assert asm["counts"] == {"LDGSTS.E.BYPASS.128": 1}
