// Solver kernel family 'spmode': decides at the start of an update whether its state step runs on the active tiles
// only (sparse) or on the whole grid (dense), and sets the dispatch sizes of those kernels.
// Sparse needs: few enough active tiles; the part of the energy error r.z that sat outside the active set at the last
// dense step small against the gate's tolerance; an open gate in the last update; and a dense step at most `period`
// updates ago.
// TBL entry: (x, y, z, group | (list slot + 1) << 8). With a list slot the dispatch is (COUNTS[slot], 1, 1).
struct ModeU {
  nSlots: u32, gslot: u32, ffslot: u32, gmax: f32,
  period: u32, nodeTiles: u32, maxFrac: f32, voidTol: f32,
  sPrevOpen: u32, calm: f32, rebuild: u32, stateEvery: u32,
  skipTol: f32, stay: f32, rebuildRatio: f32, pqSlot: u32,
};
@group(0) @binding(0) var<uniform> P: ModeU;
@group(0) @binding(1) var<storage, read_write> S: array<f32>;
@group(0) @binding(2) var<storage, read> TBL: array<vec4u>;
@group(0) @binding(3) var<storage, read_write> IND: array<vec4u>;
@group(0) @binding(4) var<storage, read_write> COUNTS: array<u32>;
var<workgroup> wMask: u32;

@compute @workgroup_size(64)
fn main(@builtin(local_invocation_index) lid: u32) {
  if (lid == 0u) {
    let nAct = COUNTS[0];
    var eligible = f32(nAct) <= P.maxFrac * f32(P.nodeTiles);
    for (var k = 0u; k < 8u; k++) { eligible = eligible && COUNTS[k] <= 65535u; }
    let voidOk = S[204u] <= P.voidTol * P.gmax * S[P.ffslot];
    let since = S[201u];
    // synced: the last dense update copied its displacement into the other buffer of the ping-pong pair, so both
    // agree outside the active set
    let synced = S[207u] > 0.5;
    // and the gate was open after the first state step of the last update: a state that is being re-converged
    // (after a move of the load or the regions) gets dense updates with their second state step
    let lastOpen = S[161u] < 0.5;
    // and a calm state: the energy error of the last update well inside the gate. Outside the active set the
    // displacement is frozen between dense updates, which is harmless only while the state hardly changes.
    let calm = S[P.gslot] <= P.calm * P.gmax * S[P.ffslot];
    // (the period counts the updates that take a state step: the void's displacement only falls behind there. With
    // stateEvery > 1 that is S[214]; otherwise every sparse update has one.)
    let sinceState = select(since, S[214u], P.stateEvery > 1u);
    // (stay > 0) A sparse update that left the gate closed by a factor of at most `stay` is followed by another sparse
    // update, i.e. by one more state step on the active tiles, instead of dense updates; two in a row at most.
    let wasSparse = S[200u] > 0.5;
    let closedRun = S[215u];
    // (with rebuildRatio: also when that reading is unreliable, see desctrl: the active set has been rebuilt since)
    let mild = S[P.gslot] <= P.stay * P.gmax * S[P.ffslot] || (P.rebuildRatio > 0.0 && S[P.pqSlot] > P.rebuildRatio * S[P.gslot]);
    let stay = P.stay > 0.0 && wasSparse && !lastOpen && closedRun < 2.0 && mild;
    let sparse = eligible && synced && voidOk && ((lastOpen && calm) || stay) && (sinceState + 1.0 < f32(P.period));
    S[215u] = select(0.0, closedRun + 1.0, stay && sparse);
    // (the copy costs a pass over the displacement: only when the next update could be sparse)
    let wantSync = eligible && voidOk && lastOpen && calm;
    if (!sparse) { S[207u] = select(0.0, 1.0, wantSync); }
    S[200u] = select(0.0, 1.0, sparse);
    S[201u] = select(0.0, since + 1.0, sparse);
    S[202u] = f32(nAct);
    S[203u] = f32(P.nodeTiles);
    // the design step's line search and step run on the active tiles in sparse updates (their lists are fresh then)
    S[210u] = select(0.0, 1.0, sparse);
    if (sparse) { S[205u] += 1.0; } else { S[206u] += 1.0; }
    if (wasSparse != sparse) { S[P.sPrevOpen] = 1.0; }  // the search direction of the other mode is not carried over
    // A sparse update whose state is far more accurate than the design step needs (its energy error below skipTol
    // times the gate's tolerance) can leave the state step out: the design step then uses the displacement as it is.
    // With stateEvery = N at most N - 1 updates in a row do so; the state step that follows measures the error again.
    let skips = S[213u];
    let veryCalm = S[P.gslot] <= P.skipTol * P.gmax * S[P.ffslot];
    let skip = sparse && P.stateEvery > 1u && veryCalm && (u32(skips) + 1u < P.stateEvery);
    S[212u] = select(0.0, 1.0, skip);
    S[213u] = select(0.0, skips + 1.0, skip);
    if (P.stateEvery > 1u) { S[214u] = select(0.0, sinceState + select(1.0, 0.0, skip), sparse); }
    var m = select(1u << 3u, 1u << 4u, sparse);
    if (skip) { m = 1u << 11u; } else { m |= 1u << 10u; }
    if (!sparse && wantSync) { m |= 1u << 5u; }
    // The coarse levels' stiffness and the coarsest level's factorization follow the design here (group 12), at the
    // start of an update that takes a state step, when a design step has run since they were built (COUNTS[8], set by
    // desctrl): the updates without a state step leave that work out.
    if (!skip && COUNTS[8] != 0u) { m |= 1u << 12u; COUNTS[8] = 0u; }
    // The active set is rebuilt after this update's design step while the grid is still dense (to notice when the
    // void has formed), before a series of sparse updates, and after every `rebuild`-th sparse update of a series
    // (the set reaches two bricks beyond the material, and the design moves by a fraction of a cell per update);
    // not while the state is being re-converged.
    let due = (u32(since) % P.rebuild) == P.rebuild - 1u;
    S[211u] = select(0.0, 1.0, !eligible || (!sparse && wantSync) || (sparse && due));
    wMask = m;
  }
  workgroupBarrier();
  let mask = wMask;
  for (var i = lid; i < P.nSlots; i += 64u) {
    let e = TBL[i];
    let grp = e.w & 255u;
    if ((grp >= 3u && grp <= 5u) || (grp >= 10u && grp <= 12u)) {
      let en = ((mask >> grp) & 1u) != 0u;
      let slot = e.w >> 8u;
      var sz = e.xyz;
      if (slot != 0u) { sz = vec3u(COUNTS[slot - 1u], 1u, 1u); }
      IND[i * 16u] = select(vec4u(0u), vec4u(sz, 0u), en);
    }
  }
}
