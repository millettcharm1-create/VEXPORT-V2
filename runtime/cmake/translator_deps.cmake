# The shader fixtures use test/shaders/build.py, its local imports and the scripts it runs (tools/rdna2spirv.py
# and tools/vk_subgroup_info.py, whose answer picks --bary-fallback). Track the shader-stage dependencies in
# make_game.py's TRANSLATION_SOURCES here too, including the native PSO catalog writer.
# Every add_custom_command that runs build.py DEPENDS on this list, so an edit to a helper such as tools/spirv_asm.py
# rebuilds the test shaders instead of leaving the last build's SPIR-V in place (BUILD-1064).
# tests/test_cmake_translator_deps.py fails when an import is missing here or a build.py rule doesn't use the list.
get_filename_component(_vexport_repo "${CMAKE_CURRENT_LIST_DIR}/../.." ABSOLUTE)
set(VEXPORT_TRANSLATOR_DEPS
    ${_vexport_repo}/runtime/test/shaders/build.py
    ${_vexport_repo}/runtime/test/shaders/compute_fixture.py
    ${_vexport_repo}/tools/bary_fallback_gs.py
    ${_vexport_repo}/tools/cfg_structure.py
    ${_vexport_repo}/tools/file_mode.py
    ${_vexport_repo}/tools/fssm_header.py
    ${_vexport_repo}/tools/fssm_unpack.py
    ${_vexport_repo}/tools/gfx10_formats.json
    ${_vexport_repo}/tools/lane_masks.py
    ${_vexport_repo}/tools/mc_command.py
    ${_vexport_repo}/tools/native_pso_hashes.py
    ${_vexport_repo}/tools/rdna2_decode.py
    ${_vexport_repo}/tools/rdna2_isa_tables.py
    ${_vexport_repo}/tools/rdna2spirv.py
    ${_vexport_repo}/tools/replace_retry.py
    ${_vexport_repo}/tools/report_paths.py
    ${_vexport_repo}/tools/shader_carve.py
    ${_vexport_repo}/tools/shader_carve_accel.py
    ${_vexport_repo}/tools/shader_ir.py
    ${_vexport_repo}/tools/shader_meta.py
    ${_vexport_repo}/tools/shader_stage_manifest.py
    ${_vexport_repo}/tools/spirv_asm.py
    ${_vexport_repo}/tools/spirv_asm_tables.py
    ${_vexport_repo}/tools/spirv_loop_guard.py
    ${_vexport_repo}/tools/spirv_opt.py
    ${_vexport_repo}/tools/spirv_stubs.py
    ${_vexport_repo}/tools/vk_subgroup_info.py
    ${_vexport_repo}/tools/wave64_emulate_opt.py
    ${_vexport_repo}/tools/wave64_halves.py)
unset(_vexport_repo)
