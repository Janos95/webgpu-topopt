// 3D DDA over the brick grid: step to the neighbouring brick across the nearest face
if (tM.x <= tM.y && tM.x <= tM.z) { cell.x += stp.x; tM.x += tDel.x; }
      else if (tM.y <= tM.z) { cell.y += stp.y; tM.y += tDel.y; }
      else { cell.z += stp.z; tM.z += tDel.z; }
      if (any(cell < vec3i(0)) || any(cell >= bd)) { cell = clamp(cell, vec3i(0), bd - vec3i(1)); tM = vec3f(1e30); }
