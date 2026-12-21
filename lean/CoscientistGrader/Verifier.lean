import Lean
import Lean.Replay

namespace CoscientistGrader

open Lean

/-- Only the three standard classical Lean axioms are ever permitted. -/
def allowedAxioms : NameSet :=
  NameSet.empty
    |>.insert `propext
    |>.insert `Classical.choice
    |>.insert `Quot.sound

/-- Canonical built-in quotient constant names allowed in the trusted base environment. -/
def standardQuotNames : NameSet :=
  NameSet.empty
    |>.insert `Quot
    |>.insert `Quot.mk
    |>.insert `Quot.lift
    |>.insert `Quot.ind

/-- Root module namespaces that neither Spec nor Candidate `.olean` may directly import. -/
def forbiddenImportRoots : NameSet :=
  NameSet.empty
    |>.insert `Lean
    |>.insert `Lake

inductive ClaimKind where
  | direct
  | canonicalNegation
  deriving Repr, BEq

structure VerifyConfig where
  specModule : Name
  specOlean : System.FilePath
  candidateOlean : System.FilePath := ""
  submissionConst : Name := Name.anonymous
  expectedConst : Name
  claimKind : ClaimKind := .direct
  specOnly : Bool := false
  deriving Repr

structure VerifyReport where
  ok : Bool
  submissionConst : Name
  expectedConst : Name
  axioms : Array Name := #[]
  replayedConstants : Nat := 0
  specReplayedConstants : Nat := 0
  candidateImports : Array Name := #[]
  targetCanonicalExpr : Option String := none
  error : Option String := none

def VerifyReport.toJson (r : VerifyReport) : Json :=
  Json.mkObj [
    ("ok", Json.bool r.ok),
    ("submission_const", Json.str r.submissionConst.toString),
    ("expected_const", Json.str r.expectedConst.toString),
    ("axioms", Json.arr (r.axioms.map (fun n => Json.str n.toString))),
    ("replayed_constants", Json.num r.replayedConstants),
    ("spec_replayed_constants", Json.num r.specReplayedConstants),
    ("candidate_imports", Json.arr (r.candidateImports.map (fun n => Json.str n.toString))),
    ("target_canonical_expr", match r.targetCanonicalExpr with | some s => Json.str s | none => Json.null),
    ("error", match r.error with | some e => Json.str e | none => Json.null)
  ]

/-- Parse a dotted Lean identifier such as `Spec.TargetStatement`. -/
def parseLeanName (s : String) : Except String Name := do
  if s.isEmpty then
    throw "Empty Lean constant/module name"
  let parts := s.splitOn "."
  let mut nm := Name.anonymous
  for p in parts do
    if p.isEmpty then
      throw s!"Malformed Lean name '{s}'"
    nm := Name.str nm p
  pure nm

private structure AuditState where
  visited : NameSet := {}
  axioms : NameSet := {}
  error : Option String := none

private abbrev AuditM := StateT AuditState IO

private def failAudit (msg : String) : AuditM Unit :=
  modify fun st =>
    match st.error with
    | some _ => st
    | none => { st with error := some msg }

/--
Exhaustive transitive dependency & axiom audit directly over the verified `Kernel.Environment`.
Never trusts cached axiom lists or environment extensions.
-/
private partial def auditConst (env : Kernel.Environment) (name : Name) : AuditM Unit := do
  if (← get).error.isSome then
    return
  if (← get).visited.contains name then
    return
  modify fun st => { st with visited := st.visited.insert name }
  let some ci := env.find? name
    | failAudit s!"Referenced constant '{name}' is missing from verified kernel environment"
      return
  if ci.isUnsafe then
    failAudit s!"Proof transitively depends on unsafe constant '{name}'"
    return
  if ci.isPartial then
    failAudit s!"Proof transitively depends on partial constant '{name}'"
    return
  match ci with
  | .axiomInfo info =>
    modify fun st => { st with axioms := st.axioms.insert info.name }
    for dep in info.type.getUsedConstants do
      auditConst env dep
  | .defnInfo info =>
    if info.safety != .safe then
      failAudit s!"Proof transitively depends on non-safe definition '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.value.getUsedConstants do
      auditConst env dep
  | .thmInfo info =>
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.value.getUsedConstants do
      auditConst env dep
  | .opaqueInfo info =>
    if info.isUnsafe then
      failAudit s!"Proof transitively depends on unsafe opaque constant '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.value.getUsedConstants do
      auditConst env dep
  | .quotInfo info =>
    if !standardQuotNames.contains info.name then
      failAudit s!"Proof transitively depends on non-standard quotient constant '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
  | .inductInfo info =>
    if info.isUnsafe then
      failAudit s!"Proof transitively depends on unsafe inductive '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.all do
      auditConst env dep
    for dep in info.ctors do
      auditConst env dep
  | .ctorInfo info =>
    if info.isUnsafe then
      failAudit s!"Proof transitively depends on unsafe constructor '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    auditConst env info.induct
  | .recInfo info =>
    if info.isUnsafe then
      failAudit s!"Proof transitively depends on unsafe recursor '{name}'"
      return
    for dep in info.type.getUsedConstants do
      auditConst env dep
    for dep in info.all do
      auditConst env dep
    for rule in info.rules do
      for dep in rule.rhs.getUsedConstants do
        auditConst env dep

/--
Extract and validate all constants from an untrusted/unreplayed `.olean` `ModuleData`
against `baseKernelEnv`, enforcing zero shadowing, zero custom axioms, zero quotients,
zero unsafe/partial constants, and internal inductive/ctor/rec consistency.
-/
private def collectAndValidateConstants
    (label : String)
    (modData : ModuleData)
    (baseKernelEnv : Kernel.Environment) :
    Except String (Std.HashMap Name ConstantInfo × NameSet) := do
  if modData.isModule then
    throw s!"{label} must not use the Lean `module` split-olean system (isModule=true is forbidden)"
  if modData.constNames.size != modData.constants.size then
    throw s!"Malformed {label} .olean: constNames.size ({modData.constNames.size}) != constants.size ({modData.constants.size})"

  let mut newConstants : Std.HashMap Name ConstantInfo := {}
  let mut nameSet : NameSet := {}
  for i in [:modData.constNames.size] do
    let nm := modData.constNames[i]!
    let ci := modData.constants[i]!
    if nm != ci.name then
      throw s!"Malformed {label} .olean: name table entry '{nm}' != constant name '{ci.name}'"
    if nameSet.contains nm then
      throw s!"Malformed {label} .olean: duplicate constant '{nm}'"
    if (baseKernelEnv.find? nm).isSome then
      throw s!"{label} attempts to shadow or overwrite existing trusted constant '{nm}'"
    if ci.isUnsafe then
      throw s!"{label} contains forbidden unsafe declaration '{nm}'"
    if ci.isPartial then
      throw s!"{label} contains forbidden partial declaration '{nm}'"
    match ci with
    | .axiomInfo _ =>
      throw s!"{label} declares forbidden axiom '{nm}'"
    | .quotInfo _ =>
      throw s!"{label} declares forbidden quotient primitive '{nm}'"
    | .defnInfo info =>
      if info.safety != .safe then
        throw s!"{label} contains non-safe definition '{nm}'"
    | .opaqueInfo info =>
      if info.isUnsafe then
        throw s!"{label} contains unsafe opaque declaration '{nm}'"
    | _ => pure ()
    nameSet := nameSet.insert nm
    newConstants := newConstants.insert nm ci

  for (nm, ci) in newConstants.toList do
    match ci with
    | .inductInfo info =>
      for m in info.all do
        if !nameSet.contains m then
          throw s!"Malformed inductive '{nm}' in {label}: mutual member '{m}' missing"
      for c in info.ctors do
        if !nameSet.contains c then
          throw s!"Malformed inductive '{nm}' in {label}: constructor '{c}' missing"
    | .ctorInfo info =>
      if !nameSet.contains info.induct then
        throw s!"Malformed constructor '{nm}' in {label}: parent inductive '{info.induct}' missing"
    | .recInfo info =>
      for m in info.all do
        if !nameSet.contains m then
          throw s!"Malformed recursor '{nm}' in {label}: parent inductive '{m}' missing"
    | _ => pure ()

  pure (newConstants, nameSet)

private partial def stripMData : Expr → Expr
  | .mdata _ e => stripMData e
  | e => e

/--
Canonical alpha-invariant, de Bruijn kernel `Expr` serialization for exact Lean-kernel
proposition equivalence & quarantine fingerprinting (closes Astra Pass 10 H10.2 & H10.3!).
Preserves exact literals, universe levels, de Bruijn indices, constants, and structure while
erasing binder names, binder infos, and source metadata.
-/
private partial def exprCanonicalSexps (e : Expr) : String :=
  match stripMData e with
  | .bvar i => s!"(b {i})"
  | .fvar id => s!"(f {id.name})"
  | .mvar id => s!"(m {id.name})"
  | .sort u => s!"(s {u})"
  | .const nm ls =>
    let lstr := ",".intercalate (ls.map toString)
    s!"(c {nm} [{lstr}])"
  | .app fn arg => s!"(a {exprCanonicalSexps fn} {exprCanonicalSexps arg})"
  | .lam _ ty body _ => s!"(l {exprCanonicalSexps ty} {exprCanonicalSexps body})"
  | .forallE _ ty body _ => s!"(p {exprCanonicalSexps ty} {exprCanonicalSexps body})"
  | .letE _ ty val body _ => s!"(e {exprCanonicalSexps ty} {exprCanonicalSexps val} {exprCanonicalSexps body})"
  | .lit (.natVal n) => s!"(n {n})"
  | .lit (.strVal s) => s!"(str {(Json.str s).compress})"
  | .proj s i inner => s!"(j {s} {i} {exprCanonicalSexps inner})"
  | .mdata _ inner => exprCanonicalSexps inner

private partial def exprAlphaEq (a b : Expr) : Bool :=
  match stripMData a, stripMData b with
  | .bvar i, .bvar j => i == j
  | .fvar i, .fvar j => i == j
  | .mvar i, .mvar j => i == j
  | .sort u, .sort v => u == v
  | .const c1 ls1, .const c2 ls2 => c1 == c2 && ls1 == ls2
  | .app f1 x1, .app f2 x2 => exprAlphaEq f1 f2 && exprAlphaEq x1 x2
  | .lam _ t1 b1 _, .lam _ t2 b2 _ => exprAlphaEq t1 t2 && exprAlphaEq b1 b2
  | .forallE _ t1 b1 _, .forallE _ t2 b2 _ => exprAlphaEq t1 t2 && exprAlphaEq b1 b2
  | .letE _ t1 v1 b1 _, .letE _ t2 v2 b2 _ =>
    exprAlphaEq t1 t2 && exprAlphaEq v1 v2 && exprAlphaEq b1 b2
  | .lit l1, .lit l2 => l1 == l2
  | .proj s1 i1 e1, .proj s2 i2 e2 => s1 == s2 && i1 == i2 && exprAlphaEq e1 e2
  | _, _ => false

private partial def parseNatLiteral (e : Expr) : Except String Nat :=
  match stripMData e with
  | .lit (.natVal n) => pure n
  | .const ``Nat.zero _ => pure 0
  | .app (.const ``Nat.succ _) inner => do
    let k ← parseNatLiteral inner
    pure (k + 1)
  | .app (.app (.app (.const ``OfNat.ofNat _) (.const ``Nat _)) inner) _ =>
    parseNatLiteral inner
  | _ =>
    throw "Spec integrity violation: Witness count constant must be a concrete Nat literal"

private partial def peelWitnessHyps (tExpr wExpr : Expr) (remaining : Nat) : Except String Unit := do
  let t := stripMData tExpr
  let w := stripMData wExpr
  match t with
  | .forallE _ hT restT _ =>
    if restT.hasLooseBVar 0 then
      throw "Spec integrity violation: WitnessStatement hypothesis aligns with dependent binder in TargetStatement"
    if remaining == 1 then
      if !exprAlphaEq w hT then
        throw "Spec integrity violation: final WitnessStatement hypothesis does not match TargetStatement in kernel"
      -- Guarantee ZERO extra unscreened universal binders or trailing implication hypotheses remain (closes Astra Pass 8 H8.1)!
      match stripMData restT with
      | .forallE _ _ _ _ =>
        throw "Spec integrity violation: TargetStatement contains additional unscreened universal binder or implication hypothesis beyond WitnessHypothesisCount"
      | _ =>
        return ()
    else
      match w with
      | .app (.app (.const ``And []) hW) restW =>
        if !exprAlphaEq hW hT then
          throw "Spec integrity violation: WitnessStatement conjunct does not match TargetStatement hypothesis in kernel"
        peelWitnessHyps (restT.lowerLooseBVars 1 1) restW (remaining - 1)
      | _ =>
        throw "Spec integrity violation: WitnessStatement has fewer conjunction hypotheses than WitnessHypothesisCount"
  | _ =>
    throw "Spec integrity violation: TargetStatement lacks matching implication hypothesis for WitnessStatement"

private partial def peelWitnessBinders (tExpr wExpr : Expr) (remainingBinders remainingHyps : Nat) : Except String Unit := do
  if remainingBinders == 0 then
    peelWitnessHyps tExpr wExpr remainingHyps
  else
    match stripMData wExpr with
    | .app (.app (.const ``Exists [_]) tyW) lamW =>
      match stripMData lamW, stripMData tExpr with
      | .lam _ tyLam bodyW _, .forallE _ tyT bodyT _ =>
        if !exprAlphaEq tyW tyT || !exprAlphaEq tyLam tyT then
          throw "Spec integrity violation: WitnessStatement binder type does not match TargetStatement in kernel"
        peelWitnessBinders bodyT bodyW (remainingBinders - 1) remainingHyps
      | _, _ =>
        throw "Spec integrity violation: WitnessStatement existential binder does not align with TargetStatement universal binder"
    | _ =>
      throw "Spec integrity violation: WitnessStatement has fewer existential binders than WitnessBinderCount"

private def verifyWitnessBindsTarget (specKernelEnv : Kernel.Environment) (specModule : Name) : Except String Unit := do
  let targetName := Name.str specModule "TargetStatement"
  let witName := Name.str specModule "WitnessStatement"
  let binderCountName := Name.str specModule "WitnessBinderCount"
  let hypCountName := Name.str specModule "WitnessHypothesisCount"
  let some (.defnInfo targetInfo) := specKernelEnv.find? targetName
    | throw s!"Spec integrity violation: '{targetName}' missing or not a definition"
  let some (.defnInfo witInfo) := specKernelEnv.find? witName
    | throw s!"Spec integrity violation: '{witName}' missing or not a definition"
  if !witInfo.levelParams.isEmpty then
    throw s!"Locked Spec WitnessStatement '{witName}' must not have universe parameters"
  if witInfo.type != Expr.sort Level.zero then
    throw s!"Locked Spec WitnessStatement '{witName}' must have type Prop"
  let some (.defnInfo binderCountInfo) := specKernelEnv.find? binderCountName
    | throw s!"Spec integrity violation: '{binderCountName}' missing (exact witness binder count required)"
  let some (.defnInfo hypCountInfo) := specKernelEnv.find? hypCountName
    | throw s!"Spec integrity violation: '{hypCountName}' missing (exact witness hypothesis count required)"
  if !binderCountInfo.levelParams.isEmpty || binderCountInfo.type != Expr.const ``Nat [] then
    throw s!"Spec integrity violation: '{binderCountName}' must have type Nat"
  if !hypCountInfo.levelParams.isEmpty || hypCountInfo.type != Expr.const ``Nat [] then
    throw s!"Spec integrity violation: '{hypCountName}' must have type Nat"
  let nBinders ← parseNatLiteral binderCountInfo.value
  let nHyps ← parseNatLiteral hypCountInfo.value
  if nBinders == 0 then
    throw "Spec integrity violation: WitnessBinderCount must be >= 1"
  if nHyps == 0 then
    throw "Spec integrity violation: WitnessHypothesisCount must be >= 1"
  peelWitnessBinders targetInfo.value witInfo.value nBinders nHyps

private def mkFail (cfg : VerifyConfig) (msg : String)
    (imports : Array Name := #[]) (replayed : Nat := 0) (specReplayed : Nat := 0) : VerifyReport :=
  {
    ok := false
    submissionConst := cfg.submissionConst
    expectedConst := cfg.expectedConst
    candidateImports := imports
    replayedConstants := replayed
    specReplayedConstants := specReplayed
    error := some msg
  }

/--
Verify BOTH `Spec.olean` AND `Candidate.olean` by independent kernel replay from a clean
trusted library base environment (closes Astra CRITICAL C4 completely):
1. Reads `Spec.olean` as raw `ModuleData` (NEVER calls `importModules` on `Spec`!).
2. Loads ONLY `Spec`'s verified library imports (no `Lean`/`Lake`, no `import all`) into `cleanBaseEnv`.
3. Replays EVERY declaration in `Spec.olean` through `Lean.Kernel.Environment.replay` onto
   `cleanBaseEnv.toKernelEnv`, defeating `debug.skipKernelTC` / `run_cmd` / `addDecl` Spec forgery!
4. Audits every `Spec` constant's transitive axioms strictly to `{propext, Classical.choice, Quot.sound}`.
5. Validates `expectedConst` is a universe-monomorphic `Prop` in `Spec`, and for `canonicalNegation`
   constructs `_root_.Not expectedConst` directly in the kernel and verifies `Spec.NegatedTargetStatement`.
6. Reads `Candidate.olean` as raw `ModuleData`, validates imports (must directly import `Spec`
   and stay within `cleanBaseEnv` imports), replays every `Candidate` constant through the kernel,
   typechecks `_coscientist_kernel_verified_target`, and audits both target AND whole-module axioms.
-/
def verifyCandidate (cfg : VerifyConfig) : IO VerifyReport := do
  let fail (msg : String) (imports : Array Name := #[]) (replayed : Nat := 0) (specReplayed : Nat := 0) : IO VerifyReport :=
    pure (mkFail cfg msg imports replayed specReplayed)

  try
    Lean.initSearchPath (← Lean.findSysroot)

    -- 1. Read Spec.olean purely as raw inert data (NEVER trust Spec without kernel replay!).
    let (specModData, _specRegion) ← Lean.readModuleData cfg.specOlean
    if specModData.isModule then
      return ← fail "Locked Spec must not use split-olean `module` system"

    let mut cleanImports : Array Import := #[]
    for imp in specModData.imports do
      if imp.importAll then
        return ← fail s!"Locked Spec import '{imp.module}' uses forbidden `import all`"
      if imp.isMeta && imp.module != `Init then
        return ← fail s!"Locked Spec import '{imp.module}' uses forbidden `meta import`"
      if !imp.isExported then
        return ← fail s!"Locked Spec import '{imp.module}' uses forbidden private import"
      if forbiddenImportRoots.contains imp.module.getRoot then
        return ← fail s!"Locked Spec directly imports forbidden compiler module '{imp.module}'"
      if imp.module == cfg.specModule then
        return ← fail s!"Locked Spec self-imports '{cfg.specModule}'"
      -- Import only normal non-meta trusted library modules into the clean base kernel env.
      if !imp.isMeta then
        cleanImports := cleanImports.push { module := imp.module }

    if cleanImports.isEmpty then
      return ← fail "Locked Spec has no trusted library imports"

    -- 2. Load ONLY immutable trusted library imports (Mathlib/Init/Std) with trustLevel=0, loadExts=false.
    let cleanBaseEnv ← Lean.importModules cleanImports {} 0 #[] false false
    let cleanBaseKernel := cleanBaseEnv.toKernelEnv

    -- 3. Validate and kernel-replay EVERY declaration introduced by Spec.olean!
    let (specConstants, specNameSet) ←
      match collectAndValidateConstants "Locked Spec" specModData cleanBaseKernel with
      | .ok pair => pure pair
      | .error err => return ← fail err

    let specKernelEnv ← Lean.Kernel.Environment.replay specConstants cleanBaseKernel

    -- 4. Audit EVERY constant in Spec.olean for zero-sorry / standard-axioms-only hygiene.
    let (_, specAudit) ← (do
      for nm in specModData.constNames do
        auditConst specKernelEnv nm
    ).run {}
    if let some err := specAudit.error then
      return ← fail s!"Locked Spec failed post-replay hygiene audit: {err}" #[] 0 specConstants.size
    for ax in specAudit.axioms do
      if !allowedAxioms.contains ax then
        return ← fail s!"Locked Spec contains disallowed axiom '{ax}'" #[] 0 specConstants.size

    -- 5. Validate expectedConst exists in replayed Spec and is a universe-monomorphic `Prop`.
    if !specNameSet.contains cfg.expectedConst then
      return ← fail s!"Locked expected statement '{cfg.expectedConst}' was not declared inside Spec.olean" #[] 0 specConstants.size
    let some expectedInfo := specKernelEnv.find? cfg.expectedConst
      | return ← fail s!"Locked expected statement '{cfg.expectedConst}' missing after Spec kernel replay" #[] 0 specConstants.size
    if !expectedInfo.levelParams.isEmpty then
      return ← fail s!"Locked expected statement '{cfg.expectedConst}' must not have universe parameters" #[] 0 specConstants.size
    if expectedInfo.type != Expr.sort Level.zero then
      return ← fail s!"Locked expected statement '{cfg.expectedConst}' must have type Prop" #[] 0 specConstants.size

    let targetExpr : Expr ←
      match cfg.claimKind with
      | .direct => pure (Expr.const cfg.expectedConst [])
      | .canonicalNegation =>
        if (cleanBaseKernel.find? `Not).isNone then
          return ← fail "Core constant `Not` missing from clean trusted base environment" #[] 0 specConstants.size
        let canonicalNot := Expr.app (Expr.const `Not []) (Expr.const cfg.expectedConst [])
        let negName := Name.str cfg.specModule "NegatedTargetStatement"
        match specKernelEnv.find? negName with
        | some (.defnInfo negInfo) =>
          if negInfo.value != canonicalNot then
            return ← fail s!"Spec integrity violation: '{negName}' does not equal canonical `_root_.Not {cfg.expectedConst}`" #[] 0 specConstants.size
        | _ =>
          return ← fail s!"Spec integrity violation: '{negName}' missing or not a definition" #[] 0 specConstants.size
        pure canonicalNot

    -- 5a. Whenever Spec defines `WitnessStatement`, enforce in the kernel that it has the
    --     EXACT SAME binder types and hypothesis propositions as `TargetStatement` (closes Astra Pass 7 H1)!
    let witName := Name.str cfg.specModule "WitnessStatement"
    if specNameSet.contains witName then
      match verifyWitnessBindsTarget specKernelEnv cfg.specModule with
      | .ok () => pure ()
      | .error err => return ← fail err #[] 0 specConstants.size

    -- 5b. If `--spec-only` audit mode was requested (used by `prepare_locked_spec` preflight!),
    --     also validate `NegatedTargetStatement`, then succeed!
    if cfg.specOnly then
      let negName := Name.str cfg.specModule "NegatedTargetStatement"
      if (cleanBaseKernel.find? `Not).isNone then
        return ← fail "Core constant `Not` missing from clean trusted base environment" #[] 0 specConstants.size
      let canonicalNot := Expr.app (Expr.const `Not []) (Expr.const cfg.expectedConst [])
      match specKernelEnv.find? negName with
      | some (.defnInfo negInfo) =>
        if negInfo.value != canonicalNot then
          return ← fail s!"Spec integrity violation: '{negName}' does not equal canonical `_root_.Not {cfg.expectedConst}`" #[] 0 specConstants.size
      | _ =>
        return ← fail s!"Spec integrity violation: '{negName}' missing or not a definition" #[] 0 specConstants.size

      let targetCanonical : Option String :=
        match expectedInfo with
        | .defnInfo dinfo => some (exprCanonicalSexps dinfo.value)
        | _ => none
      let sortedSpecAxioms := specAudit.axioms.toList.toArray.qsort (fun a b => a.toString < b.toString)
      return {
        ok := true
        submissionConst := cfg.expectedConst
        expectedConst := cfg.expectedConst
        axioms := sortedSpecAxioms
        replayedConstants := 0
        specReplayedConstants := specConstants.size
        candidateImports := #[]
        targetCanonicalExpr := targetCanonical
        error := none
      }

    -- 6. Read Candidate.olean purely as raw inert data.
    let (modData, _candRegion) ← Lean.readModuleData cfg.candidateOlean
    let importedModules := modData.imports.map (·.module)

    let mut allowedImports : NameSet := NameSet.empty.insert cfg.specModule
    for m in cleanBaseEnv.header.moduleNames do
      allowedImports := allowedImports.insert m

    let mut importsSpec := false
    for imp in modData.imports do
      if imp.importAll then
        return ← fail s!"Candidate import '{imp.module}' uses forbidden `import all`" importedModules 0 specConstants.size
      if imp.isMeta && imp.module != `Init then
        return ← fail s!"Candidate import '{imp.module}' uses forbidden `meta import`" importedModules 0 specConstants.size
      if !imp.isExported then
        return ← fail s!"Candidate import '{imp.module}' uses forbidden non-exported/private import" importedModules 0 specConstants.size
      if forbiddenImportRoots.contains imp.module.getRoot then
        return ← fail s!"Candidate directly imports forbidden compiler/metaprogramming module '{imp.module}'" importedModules 0 specConstants.size
      if !allowedImports.contains imp.module then
        return ← fail s!"Candidate imports unauthorized module '{imp.module}' not present in trusted spec import graph" importedModules 0 specConstants.size
      if imp.module == cfg.specModule then
        importsSpec := true

    if !importsSpec then
      return ← fail s!"Candidate must directly import locked specification module '{cfg.specModule}'" importedModules 0 specConstants.size

    -- 7. Validate and kernel-replay ALL candidate constants on top of replayed `specKernelEnv`.
    let (newConstants, candidateNameSet) ←
      match collectAndValidateConstants "Candidate" modData specKernelEnv with
      | .ok pair => pure pair
      | .error err => return ← fail err importedModules 0 specConstants.size

    if !candidateNameSet.contains cfg.submissionConst then
      return ← fail s!"Required submission theorem '{cfg.submissionConst}' was not declared by candidate" importedModules 0 specConstants.size

    let replayedEnv ← Lean.Kernel.Environment.replay newConstants specKernelEnv

    let some subInfo := replayedEnv.find? cfg.submissionConst
      | return ← fail s!"Submission constant '{cfg.submissionConst}' missing after kernel replay" importedModules newConstants.size specConstants.size
    match subInfo with
    | .thmInfo info =>
      if !info.levelParams.isEmpty then
        return ← fail s!"Submission theorem '{cfg.submissionConst}' must not have universe parameters" importedModules newConstants.size specConstants.size
    | _ =>
      return ← fail s!"Submission '{cfg.submissionConst}' must be a `theorem`/`lemma`, not a definition/opaque/inductive" importedModules newConstants.size specConstants.size

    let witnessName := `_coscientist_kernel_verified_target
    if (replayedEnv.find? witnessName).isSome then
      return ← fail "Unlawful reserved verification symbol '_coscientist_kernel_verified_target'" importedModules newConstants.size specConstants.size

    let checkDecl := Declaration.thmDecl {
      name := witnessName
      levelParams := []
      type := targetExpr
      value := Expr.const cfg.submissionConst []
    }
    let finalEnv ←
      match replayedEnv.addDeclCore 0 0 checkDecl none with
      | .ok env => pure env
      | .error ex =>
        let msg ← (ex.toMessageData {}).toString
        return ← fail s!"Kernel rejected '{cfg.submissionConst}' as a proof of canonical target ({cfg.expectedConst}, kind={repr cfg.claimKind}): {msg}" importedModules newConstants.size specConstants.size

    -- 8. Exhaustive transitive axiom audit over target AND every candidate constant.
    let (_, targetAuditSt) ← (auditConst finalEnv witnessName).run {}
    if let some err := targetAuditSt.error then
      return ← fail err importedModules newConstants.size specConstants.size

    let mut badAxioms : Array Name := #[]
    let mut usedAxiomsList : Array Name := #[]
    for ax in targetAuditSt.axioms do
      usedAxiomsList := usedAxiomsList.push ax
      if !allowedAxioms.contains ax then
        badAxioms := badAxioms.push ax

    let sortedAxioms := usedAxiomsList.qsort (fun a b => a.toString < b.toString)

    if !badAxioms.isEmpty then
      let badStr := ", ".intercalate (badAxioms.toList.map Name.toString)
      return {
        ok := false
        submissionConst := cfg.submissionConst
        expectedConst := cfg.expectedConst
        axioms := sortedAxioms
        replayedConstants := newConstants.size
        specReplayedConstants := specConstants.size
        candidateImports := importedModules
        error := some s!"Disallowed axioms detected in proof dependency graph: [{badStr}]"
      }

    let (_, wholeAuditSt) ← (do
      for nm in modData.constNames do
        auditConst finalEnv nm
    ).run {}
    if let some err := wholeAuditSt.error then
      return ← fail s!"Whole-module hygiene check failed: {err}" importedModules newConstants.size specConstants.size
    let mut unusedBadAxioms : Array Name := #[]
    for ax in wholeAuditSt.axioms do
      if !allowedAxioms.contains ax then
        unusedBadAxioms := unusedBadAxioms.push ax
    if !unusedBadAxioms.isEmpty then
      let badStr := ", ".intercalate (unusedBadAxioms.toList.map Name.toString)
      return {
        ok := false
        submissionConst := cfg.submissionConst
        expectedConst := cfg.expectedConst
        axioms := sortedAxioms
        replayedConstants := newConstants.size
        specReplayedConstants := specConstants.size
        candidateImports := importedModules
        error := some s!"Candidate contains unused declaration(s) depending on disallowed axioms: [{badStr}]"
      }

    return {
      ok := true
      submissionConst := cfg.submissionConst
      expectedConst := cfg.expectedConst
      axioms := sortedAxioms
      replayedConstants := newConstants.size
      specReplayedConstants := specConstants.size
      candidateImports := importedModules
      error := none
    }
  catch ex =>
    return {
      ok := false
      submissionConst := cfg.submissionConst
      expectedConst := cfg.expectedConst
      error := some s!"Verification exception: {ex}"
    }

end CoscientistGrader
