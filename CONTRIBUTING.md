# Contributing to `nimer-render`

Thank you for your interest in contributing to `nimer-render`! Every contribution is published under the **Apache License, Version 2.0** and must adhere to our clean-room engineering standards.

---

## 1. Clean-Room Contributor Agreement

By submitting a pull request or patch to this repository, you confirm and agree that:

1. **Apache-2.0 Licensing**: Your contribution is your original work and is licensed to the project and all recipients under the [Apache License, Version 2.0](./LICENSE).
2. **Strict Clean-Room Practice**:
   - You have **not** copied, translated, adapted, or inspected source code, internal documentation, or test expectations from any GPL, AGPL, or proprietary CAD/BIM/3D rendering software (including, without limitation, `LibreDWG`, `libdxfrw`, `SolveSpace`, `PyMuPDF`, `Chili3D`, `xeokit`, or GPL modules of CGAL).
   - If you use AI coding assistants, these clean-room rules were included in their instructions and they were never pointed at copyleft or proprietary repositories.
3. **Synthetic Test Fixtures Only**:
   - **Never** commit customer architectural drawings, proprietary CAD/BIM models, or unlicensed drawings downloaded from the web.
   - Every test fixture in `tests/` must be synthetically constructed by our own test code.
4. **Factual Descriptions & Branding**:
   - Describe technical capabilities factually (e.g., *"renders 2D CAD display lists and `.glb` building storeys"*). Never use third-party trademarks (`AutoCAD`, `TrustedDWG`, `SketchUp`, `Revit`) in package branding, titles, logos, or watermarks.

---

## 2. Dependency & Bundle Budget Rules

- **Zero Runtime Dependencies for Core**: `dependencies` in `package.json` must remain empty. All WGSL/GLSL shaders, matrices, BVH structures, solar math, BCF viewpoint serializers, and multi-window sync protocols live directly in TypeScript.
- **Permissive Optional Peer Dependencies Only**: Only MIT, Apache-2.0, BSD, or ISC optional peer dependencies (such as `three` MIT for `nimer-render/three`) are permitted.
- **Viewer Bundle Size Ceiling**: The minified + gzipped core bundle must stay strictly below `450 KB` (enforced automatically by `tests/bundle-and-license.test.ts`).
- **Zero Stubs or Placeholders**: Every public class, shader, pass, and method must be genuinely implemented and covered by automated Vitest unit tests.

---

## 3. Running Checks Locally

Before opening a pull request, ensure the entire verification suite passes with zero errors or warnings:

```bash
npm install
npm run check
```

`npm run check` executes:
1. `npm run typecheck` (`tsc --noEmit` in strict mode)
2. `npm run build` (`tsup` ESM + CJS + `.d.ts` declaration build)
3. `npm test` (`vitest run` across all rendering, recovery, solar, BCF, multi-window, gesture, and bundle-budget tests)
