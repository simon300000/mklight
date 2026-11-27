import type { Renderers } from '../registry'
import { BeamCausticView, beamCausticKeyNumbers } from './BeamCaustic'
import { BeamProfileView, beamProfileKeyNumbers } from './BeamProfile'
import { acceptsBeamCaustic, acceptsBeamProfile } from './beam'

/** The laser beam analyses (category `beam`). */
export const BEAM_RENDERERS: Renderers = {
  beam_profile: { accepts: acceptsBeamProfile, View: BeamProfileView, keyNumbers: beamProfileKeyNumbers },
  beam_caustic: { accepts: acceptsBeamCaustic, View: BeamCausticView, keyNumbers: (r) => beamCausticKeyNumbers(r) },
}
