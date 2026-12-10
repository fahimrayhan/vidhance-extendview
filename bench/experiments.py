"""The runs of each phase: (name, model spec, training overrides). Model specs are documented in models.py, training
options in engine.DEFAULTS. The phase and the name are the last two folders of a run: <out>/<phase>/<name>.
"""
NAF = dict(arch='unet', block='naf', width=32)          # 4.0 M parameters: the network of the results
RES = dict(arch='unet', block='res', width=32)
FAST = dict(arch='fast', fusion='early')                # a small network for a whole frame in one pass (models.Fast)

PHASES = {
    # the NAF U-Net without a thermal input (naf_none) and with its own thermal encoder (naf_dual)
    'A_fusion': [('naf_' + f, dict(NAF, fusion=f), {}) for f in ('none', 'dual')],

    # other networks, RGB only, each with its own learning rate
    'B_arch': [(n + '_rgb', dict(spec, fusion='none'), cfg)
               for n, spec, cfg in (('aod', dict(arch='aod'), dict(lr=1e-3)),
                                    ('tinyphys', dict(arch='tinyphys'), dict(lr=1e-3)),
                                    ('ffa', dict(arch='ffa'), dict(lr=2e-4, batch=4)),
                                    ('res', RES, dict(lr=1e-4)),          # diverges at 4e-4 (no normalisation layers)
                                    ('naf', NAF, {}))],

    # a transformer for joint dehazing and fusion (models.Joint, the network of IASSF). Half the batch of the NAF U-Net
    # (12 GB) and twice the steps, so the same 160,000 crops; the learning rate of its paper
    'C_transformer': [('iassf', dict(arch='iassf', fusion='dual'), dict(lr=2e-4, batch=4, iters=40000, val_every=2000, warmup=600))],

    # small networks for embedded hardware (models.Fast): the width, the fold of the frame (4 or 2), more blocks, the block of the
    # NAF U-Net, and a gain on the thermal contrast. Scored on whole frames (tile 0): nothing in them depends on the frame size
    'D_fast': [('fast_' + n, dict(FAST, **s), dict(lr=4e-4, tile=0))
               for n, s in (('w8', dict(width=8)), ('w16', dict(width=16)), ('w32', {}), ('w64', dict(width=64)),
                            ('w16_deep', dict(width=16, enc=(1, 2, 2), mid=4, dec=(2, 2, 1))),
                            ('w24_deep', dict(width=24, enc=(1, 2, 2), mid=4, dec=(2, 2, 1))),
                            ('gate_w32', dict(block='gate', width=32, enc=(2, 2), mid=4, dec=(2, 2))),
                            ('w16_lift', dict(width=16, lift=True)), ('w32_lift', dict(width=32, lift=True)),
                            ('d2_w8', dict(down=2, width=8)), ('d2_w16', dict(down=2, width=16)), ('d2_w32', dict(down=2, width=32)))],
}
