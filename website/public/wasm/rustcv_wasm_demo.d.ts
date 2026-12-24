/* tslint:disable */
/* eslint-disable */

export class RustCvProcessor {
    free(): void;
    [Symbol.dispose](): void;
    constructor();
    /**
     * Process a live RGBA frame from `<canvas>` through `rustcv::Mat` + `rustcv::imgproc`.
     *
     * `mode`:
     * - `0`: Passthrough (Color)
     * - `1`: Grayscale (BT.601)
     * - `2`: Sobel Edge Detection (3x3)
     * - `3`: Separable Gaussian Blur (5x5)
     * - `4`: Sharpen (3x3 kernel)
     * - `5`: Mean Threshold (Binary)
     * - `6`: Thermal / Jet Colormap
     */
    process_rgba(rgba: Uint8Array, width: number, height: number, fps: number, draw_box: boolean, draw_hud: boolean, mode: number): void;
    /**
     * Generate an animated synthetic frame in WASM (no camera required) and run
     * the exact same `rustcv::Mat` + `rustcv::imgproc` pipeline.
     */
    render_simulated(rgba: Uint8Array, width: number, height: number, frame_idx: number, fps: number, draw_box: boolean, draw_hud: boolean, mode: number): void;
}

export type InitInput = RequestInfo | URL | Response | BufferSource | WebAssembly.Module;

export interface InitOutput {
    readonly memory: WebAssembly.Memory;
    readonly __wbg_rustcvprocessor_free: (a: number, b: number) => void;
    readonly rustcvprocessor_new: () => number;
    readonly rustcvprocessor_process_rgba: (a: number, b: number, c: number, d: any, e: number, f: number, g: number, h: number, i: number, j: number) => void;
    readonly rustcvprocessor_render_simulated: (a: number, b: number, c: number, d: any, e: number, f: number, g: number, h: number, i: number, j: number, k: number) => void;
    readonly __wbindgen_externrefs: WebAssembly.Table;
    readonly __wbindgen_malloc: (a: number, b: number) => number;
    readonly __wbindgen_free: (a: number, b: number, c: number) => void;
    readonly __wbindgen_start: () => void;
}

export type SyncInitInput = BufferSource | WebAssembly.Module;

/**
 * Instantiates the given `module`, which can either be bytes or
 * a precompiled `WebAssembly.Module`.
 *
 * @param {{ module: SyncInitInput }} module - Passing `SyncInitInput` directly is deprecated.
 *
 * @returns {InitOutput}
 */
export function initSync(module: { module: SyncInitInput } | SyncInitInput): InitOutput;

/**
 * If `module_or_path` is {RequestInfo} or {URL}, makes a request and
 * for everything else, calls `WebAssembly.instantiate` directly.
 *
 * @param {{ module_or_path: InitInput | Promise<InitInput> }} module_or_path - Passing `InitInput` directly is deprecated.
 *
 * @returns {Promise<InitOutput>}
 */
export default function __wbg_init (module_or_path?: { module_or_path: InitInput | Promise<InitInput> } | InitInput | Promise<InitInput>): Promise<InitOutput>;
