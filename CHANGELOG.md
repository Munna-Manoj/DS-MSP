# Changelog

All notable changes to this project are documented here. The format is based on
[Keep a Changelog](https://keepachangelog.com/), and this project adheres to
[Semantic Versioning](https://semver.org/).

## [0.36.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.35.0...v0.36.0) (2026-12-24)


### Features

* **boards:** printable calibration boards in any marker dictionary, with a Studio designer ([#158](https://github.com/Munna-Manoj/DS-MSP/issues/158)) ([5dc0f56](https://github.com/Munna-Manoj/DS-MSP/commit/5dc0f561f30d35c430e50297197d89bc82af944b))

## [0.35.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.34.0...v0.35.0) (2026-12-23)


### Features

* **rig:** never replace a result, and show photos already calibrated instead of calibrating them again ([#156](https://github.com/Munna-Manoj/DS-MSP/issues/156)) ([4356a57](https://github.com/Munna-Manoj/DS-MSP/commit/4356a5769361063f01fa1c58df9c5dbb871e6b50))

## [0.34.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.33.0...v0.34.0) (2026-12-23)


### Features

* **agent:** let coding assistants calibrate through DS-MSP, with cameras named as the user names them ([#154](https://github.com/Munna-Manoj/DS-MSP/issues/154)) ([59ed879](https://github.com/Munna-Manoj/DS-MSP/commit/59ed879208fc7cd237ade66fbc1e63706645cf39))

## [0.33.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.32.3...v0.33.0) (2026-12-21)


### Features

* **detect:** detect each photo once and reuse it in every later step ([#152](https://github.com/Munna-Manoj/DS-MSP/issues/152)) ([8216998](https://github.com/Munna-Manoj/DS-MSP/commit/8216998119e8d1798d54cba8109c4367a065f0d1))

## [0.32.3](https://github.com/Munna-Manoj/DS-MSP/compare/v0.32.2...v0.32.3) (2026-12-21)


### Bug Fixes

* **studio:** use only readable photos and pair them by capture ([#150](https://github.com/Munna-Manoj/DS-MSP/issues/150)) ([2c131ff](https://github.com/Munna-Manoj/DS-MSP/commit/2c131ff2df8a242a9b00832a6721040a0d931e4c))

## [0.32.2](https://github.com/Munna-Manoj/DS-MSP/compare/v0.32.1...v0.32.2) (2026-12-17)


### Bug Fixes

* **io:** preserve large frame IDs in exports and diagnostics ([#147](https://github.com/Munna-Manoj/DS-MSP/issues/147)) ([4f614cb](https://github.com/Munna-Manoj/DS-MSP/commit/4f614cbb74591a444f3f86f6ef147aa0e69beb0f))
* **studio:** keep uncertainty within shared camera visibility ([#146](https://github.com/Munna-Manoj/DS-MSP/issues/146)) ([a993549](https://github.com/Munna-Manoj/DS-MSP/commit/a99354923f1d5460693dd30dd6dc09320f86c954))

## [0.32.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.32.0...v0.32.1) (2026-12-13)


### Bug Fixes

* harden Studio and improve documentation readability ([0131644](https://github.com/Munna-Manoj/DS-MSP/commit/013164446449590345b22206cb0a4dc944674460))


### Documentation

* apply reader-first review to all 89 pages ([21712fb](https://github.com/Munna-Manoj/DS-MSP/commit/21712fbba91aedd9c91e072e1e2b47e056f80c38))
* connect camera geometry to measured observations and interactive examples ([#144](https://github.com/Munna-Manoj/DS-MSP/issues/144)) ([8d0e644](https://github.com/Munna-Manoj/DS-MSP/commit/8d0e64477e7657819782dbc113f555e75a8e7a68))
* keep book and example setup navigation explicit ([678f235](https://github.com/Munna-Manoj/DS-MSP/commit/678f235aad2281b0bef2fd4e281aa1bb0e87ebce))
* organize calibration, Python, and concepts reading paths ([abc3fd2](https://github.com/Munna-Manoj/DS-MSP/commit/abc3fd29be4bb3ff0f4e3643010cd9cba69c4f34))
* review all 89 pages for calibration, Python, and geometry ([d8e0fc9](https://github.com/Munna-Manoj/DS-MSP/commit/d8e0fc96745508c3ef8daadcd1399f6b8ab00017))

## [0.32.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.31.0...v0.32.0) (2026-12-10)


### Features

* **web:** camera-models page on a real lens, working drag, RadTan unproject near the fold ([88a6b55](https://github.com/Munna-Manoj/DS-MSP/commit/88a6b554d92b83d17862a66e0fd1b27517d377ed))
* **web:** camera-models page opens on a real lens and states what it covers ([df9dec1](https://github.com/Munna-Manoj/DS-MSP/commit/df9dec19df2fb7acf043349ddc2cce1c64da7198))


### Bug Fixes

* **models:** RadTan unproject converges near the fold ([eb88bc2](https://github.com/Munna-Manoj/DS-MSP/commit/eb88bc2dbc8f67c61501a25e8ec53c83f1aacaab))
* **web:** camera-models page drag, labels, RadTan view and DS note ([2000980](https://github.com/Munna-Manoj/DS-MSP/commit/2000980e2cc13ac15cbc501530ce100b7bc7e130))

## [0.31.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.30.1...v0.31.0) (2026-12-09)


### Features

* **web:** Convert page works on a first visit, including from a screenshot of a lens.png ([5861842](https://github.com/Munna-Manoj/DS-MSP/commit/5861842a507e9a0e8d9875b89d35d2da374aff41))
* **web:** let a first-time visitor use the Convert page without files ([55f78f9](https://github.com/Munna-Manoj/DS-MSP/commit/55f78f9f4bb015057043fc4ce82ea8150a985e7f))
* **web:** open a screenshot of a lens.png on the Convert page ([7130b12](https://github.com/Munna-Manoj/DS-MSP/commit/7130b128772411ccd153bf9bb5c6ef96f3a804ce))

## [0.30.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.30.0...v0.30.1) (2026-12-08)


### Documentation

* new README, step-by-step Studio guides, browser lens converter and assistant kit ([e962f65](https://github.com/Munna-Manoj/DS-MSP/commit/e962f6566d9c19f4d0b6d13baee4e00ea42d141e))
* **skills:** install the verdict from PyPI 0.30.0 ([9297543](https://github.com/Munna-Manoj/DS-MSP/commit/9297543f708899b76948537ce4e9a85a6f9932f2))

## [0.30.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.29.0...v0.30.0) (2026-12-08)


### ⚠ BREAKING CHANGES

* **rig:** no live browser view opens during a rig calibration; webviewer and --no-webviewer are deprecated and ignored.
* **rig:** the CLI exit code is the decision: 2 now means PROCEED WITH CAUTION (usable) and 3 DO NOT USE; usage errors exit 1, not 2.

### Features

* **rig:** one decision per calibration, with validation and what to fix ([1fde7d5](https://github.com/Munna-Manoj/DS-MSP/commit/1fde7d52c09e94dc9b54d9c2e8996d59dea473d8))
* **rig:** one-page evaluation of every rig calibration ([dc45dc4](https://github.com/Munna-Manoj/DS-MSP/commit/dc45dc429b4bb80b7b6232d2151de26f9fc79ca7))
* **rig:** remove the live 3D pond view ([ee0f3ec](https://github.com/Munna-Manoj/DS-MSP/commit/ee0f3ecbb007eea824dbbbdcb09b400f26c748ab))


### Bug Fixes

* **adapt:** reach the bounded optimum when a lensinfo conversion leaves the range ([446854d](https://github.com/Munna-Manoj/DS-MSP/commit/446854d2e4aa0f7724c2ae123987822517bb2501))
* **adapt:** report parameters at bounds and capped fits in convert ([ad650b3](https://github.com/Munna-Manoj/DS-MSP/commit/ad650b34ad11bc20597859d7888bfea415e3cba7))
* **adapt:** score a corner outside the target's valid range like one with no image ([1af3bf8](https://github.com/Munna-Manoj/DS-MSP/commit/1af3bf8283ae2b24ead96c856bfc45e70987e119))
* **calib:** keep the lower-median of the radial and pinhole seeds ([f5978e5](https://github.com/Munna-Manoj/DS-MSP/commit/f5978e58b24aa6ae5edc0f61831c197d027866fe))
* **calib:** rank multi-start seeds by robust cost, not median ([a08788b](https://github.com/Munna-Manoj/DS-MSP/commit/a08788b6b3f7c5241bab4f8deb22ae0bece58e68))
* **cli:** let --save-dir override save_path in ds-msp-calibrate --config ([e54d9cc](https://github.com/Munna-Manoj/DS-MSP/commit/e54d9cc82e41251d8ddbbd56479a0e14a546ffe6))
* **convert:** report bad input as one error line, not a traceback ([ea9655a](https://github.com/Munna-Manoj/DS-MSP/commit/ea9655a31376c095f41e30df8939739545dd52eb))
* **examples:** compute the model-evaluation verdict from the run ([b70517c](https://github.com/Munna-Manoj/DS-MSP/commit/b70517cedaba34e1793467791f285f2d7fd30e04))
* **io:** keep lens.png QR codes clear of the edge so a cropped copy decodes ([41fd1fb](https://github.com/Munna-Manoj/DS-MSP/commit/41fd1fbcfd53605ace898bc1e6647fb344f222c0))
* **io:** read a lens.png screenshot saved as JPEG or WebP ([f593222](https://github.com/Munna-Manoj/DS-MSP/commit/f59322277dbc37111b002732e27319625f3c7435))
* **io:** read Blender ground truth in OpenCV camera axes ([9ff3a1a](https://github.com/Munna-Manoj/DS-MSP/commit/9ff3a1a58ac0327968aded4e053761307aa6f2ed))
* **io:** show reader errors in full and name a wrong input file ([1996790](https://github.com/Munna-Manoj/DS-MSP/commit/1996790fe39d83d6a4f532456a9d026938536006))
* **lut:** report an output folder that cannot be made, not a traceback ([49c1ab3](https://github.com/Munna-Manoj/DS-MSP/commit/49c1ab331d53681550808a6ba3abdf80ce7dfb12))
* **rig:** check the board-level radial lens against the pinhole seed ([22c92d1](https://github.com/Munna-Manoj/DS-MSP/commit/22c92d1d32ccc0b6a27d86096a6647a496e59b4b))
* **rig:** count boards and left-out views in the singular ([2065350](https://github.com/Munna-Manoj/DS-MSP/commit/206535053d917f6de015843616343a06923d2265))
* **rig:** count cameras with no pose in the evaluation summary ([510569e](https://github.com/Munna-Manoj/DS-MSP/commit/510569e32c538945c37bda86736db11eb7287bf7))
* **rig:** count one camera or board in the singular ([4c3de56](https://github.com/Munna-Manoj/DS-MSP/commit/4c3de56fa408c23059c5a7eab491b01f021fdfb3))
* **rig:** honest convergence status and TLS-consistent covariance ([4edc105](https://github.com/Munna-Manoj/DS-MSP/commit/4edc1055ffb4a9cf6ff4e256c9e5b3e8c216edf4))
* **rig:** link cameras only through consistent frame samples ([ab744c6](https://github.com/Munna-Manoj/DS-MSP/commit/ab744c61f7fba3ea5a1f6cfc355c76a60831c5d8))
* **rig:** name frames with gross corners in the decision ([3785eb9](https://github.com/Munna-Manoj/DS-MSP/commit/3785eb9415ded08fdd288549fd07a7a09c8e7792))
* **rig:** say why precision is missing instead of blaming the gate ([d00892c](https://github.com/Munna-Manoj/DS-MSP/commit/d00892c918342373dbb12a7e9f22fcb3fa07bbd6))
* **rig:** wrap evaluation reasons instead of cutting them at "; " ([26a780a](https://github.com/Munna-Manoj/DS-MSP/commit/26a780acc71608850ca62b22cea3540a30fea134))
* **studio:** calibrate the live photos the button counted ([4b6fb03](https://github.com/Munna-Manoj/DS-MSP/commit/4b6fb031339a122bb46a31e905512f1ddc9f74cb))
* **studio:** caption the rig 3D view by moment, one camera by photo ([036ab2f](https://github.com/Munna-Manoj/DS-MSP/commit/036ab2fca9946b0aa8615895873a593021b0916c))
* **studio:** count one camera pair in the singular ([0c35785](https://github.com/Munna-Manoj/DS-MSP/commit/0c35785090420132c25cd3482c736fdf9248d57b))
* **studio:** count the rig player in moments the shown camera saw ([c6b49b8](https://github.com/Munna-Manoj/DS-MSP/commit/c6b49b8bf022c8463536da7846792a1f203ca347))
* **studio:** defects found while writing the Studio guides ([e906136](https://github.com/Munna-Manoj/DS-MSP/commit/e906136f90d8616d302385abb9e33c7281a37d47))
* **studio:** fit the lens-file check reference from both seeds ([22329dc](https://github.com/Munna-Manoj/DS-MSP/commit/22329dcc9cc62367e8c4afcab8e96fc2aa8b915d))
* **studio:** highlight Export on an export's job page ([3d2f8a5](https://github.com/Munna-Manoj/DS-MSP/commit/3d2f8a5bef439fc74068cca5a4d73eabd4486693))
* **studio:** keep looking for the board in a rig camera's photos ([77bcfe1](https://github.com/Munna-Manoj/DS-MSP/commit/77bcfe1ee26e5748d51a47c724afded0886f3eb8))
* **studio:** keep the measure button running until every lens is done ([a0aa0e0](https://github.com/Munna-Manoj/DS-MSP/commit/a0aa0e054ef01491fcc510f53048a97c556c0f19))
* **studio:** label the result header's frame count as moments used ([53ede8a](https://github.com/Munna-Manoj/DS-MSP/commit/53ede8a6f446a5799fc3229738050fc024986ecd))
* **studio:** measure every lens of the sample rig, and say which failed ([69cf114](https://github.com/Munna-Manoj/DS-MSP/commit/69cf1143796050778555acb3ae2361352784b97a))
* **studio:** name the opened file in the terminal conversion command ([3f51bfb](https://github.com/Munna-Manoj/DS-MSP/commit/3f51bfb7dd0aeb02f6982b764d9e4487d0a85b26))
* **studio:** pick a wide standard lens by its fit, not by its width ([05b772a](https://github.com/Munna-Manoj/DS-MSP/commit/05b772a4412dd38ec337c10fe2b48db8eac72680))
* **studio:** say "1 camera", not "1 cameras" ([59c6783](https://github.com/Munna-Manoj/DS-MSP/commit/59c67837e7fd0b1dba02ccd804878d10c0d2ef0b))
* **studio:** say physical accuracy was not measured when it was not ([3969692](https://github.com/Munna-Manoj/DS-MSP/commit/39696920908d66203e92133e52641d1c4de76c8e))
* **studio:** seed the live provisional lens like the calibration ([c184eaa](https://github.com/Munna-Manoj/DS-MSP/commit/c184eaa0190abca242a7b2540a20e73343b3160a))
* **studio:** show a result's lengths in the unit chosen at setup ([b5f843b](https://github.com/Munna-Manoj/DS-MSP/commit/b5f843b0a646d2e298f1fafe5b3777b74d264328))
* **studio:** show each check's outcome in Technical details ([0d21a2d](https://github.com/Munna-Manoj/DS-MSP/commit/0d21a2d52451428a29acc9cc80aece65531aa817))
* **studio:** show pair position uncertainty in one unit on the rig result ([0452c20](https://github.com/Munna-Manoj/DS-MSP/commit/0452c20af660abd01c7daff17108d8956a5f2f9d))
* **studio:** show the result's median and p95 error on the job page ([8763d65](https://github.com/Munna-Manoj/DS-MSP/commit/8763d652541abbecd26b585aeb1cdfa528eec2e9))
* **studio:** work out the lens pick whatever type the camera starts at ([85690eb](https://github.com/Munna-Manoj/DS-MSP/commit/85690eba9e9075bf1512c7d18adc165c5f520a87))
* **studio:** wrap prose at spaces and paths only after / or - ([d62ac6b](https://github.com/Munna-Manoj/DS-MSP/commit/d62ac6ba3606d84768bf595be40215d01f4d0ec6))
* **studio:** wrap the terminal conversion command and let it be copied ([58d8984](https://github.com/Munna-Manoj/DS-MSP/commit/58d898463c49b5709bd2fbcf0ce57a6252d6f178))
* **tools:** let a rig replay into a new folder verify ([ef27ab9](https://github.com/Munna-Manoj/DS-MSP/commit/ef27ab9f0b0335166173667352256880f5a2d203))
* **tools:** let a rig replay into a new folder verify ([ab2c016](https://github.com/Munna-Manoj/DS-MSP/commit/ab2c016e59423406ddf9c9441554aa8ca742b7a2))


### Performance

* **adapt:** reuse the all-corners fit when a pinhole conversion sweeps its field of view ([2d4143e](https://github.com/Munna-Manoj/DS-MSP/commit/2d4143e78e860263bdc3519350b7fc1be48e1282))
* **calib:** check the radial seed on 12 views, replace it only when clearly worse ([4a84578](https://github.com/Munna-Manoj/DS-MSP/commit/4a845787f0c3f0f2cc73902a16f14fbd6adecc67))
* **calib:** make the camera seed path cheaper without changing any result ([15f8957](https://github.com/Munna-Manoj/DS-MSP/commit/15f8957e05d6e6862c3620af0dc77731cbb352e0))
* **io:** read each distinct image once while scanning a lens.png for QR codes ([f51927a](https://github.com/Munna-Manoj/DS-MSP/commit/f51927a3a49897a1ddaf721f3dd0d0f6f7676ca9))


### Documentation

* **adr:** record ADR-0045, pick a standard lens by its fit ([797e991](https://github.com/Munna-Manoj/DS-MSP/commit/797e991dcf31b6531f3209f1652ef8a3c2f2eba0))
* **adr:** state what ADR-0045 supersedes and score every rule cell ([26f4eda](https://github.com/Munna-Manoj/DS-MSP/commit/26f4eda026e4cee72f11751aaf072b55101852ce))
* **learn:** quote the measured TUM-VI stereo extrinsics result ([d3de83f](https://github.com/Munna-Manoj/DS-MSP/commit/d3de83fd3ee5fe325ae55c623eb7607ef4ad60f3))
* remove the rig pond replay ([b4e3569](https://github.com/Munna-Manoj/DS-MSP/commit/b4e356931265a2c6d47f76807e0aef03a6924059))
* rig calibration tutorial and reference in FastAPI style ([c0a8c35](https://github.com/Munna-Manoj/DS-MSP/commit/c0a8c3506dd591092ac34bfea7765b8392707645))
* **rig:** describe frame-naming decision reasons ([e77f2ae](https://github.com/Munna-Manoj/DS-MSP/commit/e77f2ae81b5fae9bb0be2bf1cf317f4aed295385))
* **rig:** read the one-page evaluation first ([2d1861b](https://github.com/Munna-Manoj/DS-MSP/commit/2d1861b13daa123e853a1b85c1b6acdc6bda78ae))
* **rig:** real output from the current code, plain wording ([1131452](https://github.com/Munna-Manoj/DS-MSP/commit/1131452454d6e6c7dd4c4fa718c956d3cae1918d))
* **srs:** state the fit-based lens pick in FR-UI-014 and mark ADR-0034 ([1f246ef](https://github.com/Munna-Manoj/DS-MSP/commit/1f246efd429cf70ea296ebf65e21aa8a0d6b12b6))

## [0.29.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.28.1...v0.29.0) (2026-11-29)


### Features

* **adapt:** add convert() profiles; fit the calibrated disk by default ([95f39ec](https://github.com/Munna-Manoj/DS-MSP/commit/95f39ec0fa08bc36d3976495dc5ecd9dabb9d24c))
* **detect:** one tuned ChArUco setting for every workflow ([2e4b607](https://github.com/Munna-Manoj/DS-MSP/commit/2e4b607ebc306071a4a62b68791628c09a20f010))
* **detect:** three-level ChArUco detector setting, refined by default ([ac29bc0](https://github.com/Munna-Manoj/DS-MSP/commit/ac29bc04ef225a1f312c710966a3eb4f25bd1d1c))
* **io:** calmer lens.png palette; name old-format QR codes correctly ([7555da4](https://github.com/Munna-Manoj/DS-MSP/commit/7555da4b0ce042be134061405be441b8e99d1867))
* **io:** colour lens.png views by incidence angle, weight as brightness ([001d96e](https://github.com/Munna-Manoj/DS-MSP/commit/001d96ea2b0e3be6cc2f7f561bb49eefd1a85fb8))
* **io:** lensinfo v2 keeps the original calibration in a converted file ([dc2e50c](https://github.com/Munna-Manoj/DS-MSP/commit/dc2e50c21f3952d51ae1a8b809fc465ecc51ecdc))
* **io:** lensinfo v2 keeps the original calibration; safe fisheye-to-pinhole conversion ([0619320](https://github.com/Munna-Manoj/DS-MSP/commit/061932053aa9ccc97fca62f0fd7c6ae8e0793d9a))
* **io:** save each calibrated lens as intrinsics.json ([6147fb7](https://github.com/Munna-Manoj/DS-MSP/commit/6147fb793040dddd35595669862ee2c71931a4f3))
* **io:** write a 1 KB lensinfo export and lens.png; add ds-msp convert ([90d3a43](https://github.com/Munna-Manoj/DS-MSP/commit/90d3a43a1b4e9953925857d7ae2fc7e3b0b4772c))
* lensinfo export, lens.png and ds-msp convert; convert() profiles ([cafd048](https://github.com/Munna-Manoj/DS-MSP/commit/cafd048d341935e49009408c452fbeae71a4fe4a))
* **rig:** --bridge-graph strict on ds-msp-calibrate-rig ([0730804](https://github.com/Munna-Manoj/DS-MSP/commit/0730804d5a7851b44be6a4ec17bab350621c6f57))
* **rig:** explain strict bridge refusals without exporting weak links ([30c9309](https://github.com/Munna-Manoj/DS-MSP/commit/30c9309aea0817fa3ca250837c2814c0177473d0))
* **rig:** opt-in strict bridge between non-overlapping camera groups ([4b96d5c](https://github.com/Munna-Manoj/DS-MSP/commit/4b96d5c7e264b7877c965230a44671bec6f7078a))
* **rig:** opt-in strict transitive bridge between camera groups ([e654fb4](https://github.com/Munna-Manoj/DS-MSP/commit/e654fb4de5cd25234ba6ae7c3d064307ddd80786))
* **rig:** per-camera starting lens sources ([48847bb](https://github.com/Munna-Manoj/DS-MSP/commit/48847bbf5351d5335036b5881d65640a77912c2b))
* **rig:** per-corner target refinement on a single board ([0a77d38](https://github.com/Munna-Manoj/DS-MSP/commit/0a77d383286163c81588ef24186d4a7bc1e53b91))
* **rig:** refuse a strict calibration whose retained data lose the bridge ([40d5089](https://github.com/Munna-Manoj/DS-MSP/commit/40d5089f22c4ba3c2e0d82e282d027ad9e7622ed))
* **rig:** strict mode merges boards only from validated fixed pairs ([f1a1f59](https://github.com/Munna-Manoj/DS-MSP/commit/f1a1f59dd2a82f01c8c7508a52b85143245a9c5d))
* **studio:** board pose and live reprojection error in live capture ([4fa4427](https://github.com/Munna-Manoj/DS-MSP/commit/4fa44274ff9cdc2860a6717e24bc5dec7ccec8ae))
* **studio:** choose where live captures and results are saved, never mix cameras ([cbd3223](https://github.com/Munna-Manoj/DS-MSP/commit/cbd32233afadb2e66a448aa54ce592d87932cbe4))
* **studio:** guide fisheye-to-pinhole conversion; never show a failed fit as a result ([06eba77](https://github.com/Munna-Manoj/DS-MSP/commit/06eba777faeb03773fbbe9b525f0979d0a86ee15))
* **studio:** lens fingerprint on results and a Convert page ([6d7f035](https://github.com/Munna-Manoj/DS-MSP/commit/6d7f035b40ed93dd489893a8f962c891202289c2))
* **studio:** live camera capture for one camera's intrinsics ([0e727b7](https://github.com/Munna-Manoj/DS-MSP/commit/0e727b711a2da536031fe9de9da57c3a5b5621c4))
* **studio:** live capture on every platform; V4L2 on Linux only ([ba2862d](https://github.com/Munna-Manoj/DS-MSP/commit/ba2862d85e4407c47c2299aeb6cbcc19d73a876f))
* **studio:** live lens from a background run of the real calibration ([df0a31a](https://github.com/Munna-Manoj/DS-MSP/commit/df0a31a142b572cfd77623f86e0a186e32634bc6))
* **studio:** one rig job for every camera count, with per-camera starting lenses ([123b8cd](https://github.com/Munna-Manoj/DS-MSP/commit/123b8cd8590a7ef4b03161a271f354d3a297e805))
* **studio:** show where a converted lens came from; save and reopen it ([a92ab86](https://github.com/Munna-Manoj/DS-MSP/commit/a92ab863ab6c0bc4b78159c959b560f6773fdf14))
* **studio:** unified calibration, live camera capture, lens fingerprint and Convert ([98b5148](https://github.com/Munna-Manoj/DS-MSP/commit/98b5148b5fc7acd982ea6189d4a5e6d3534ef33c))
* **studio:** unified setup and result pages for one camera, stereo and rigs ([5a934a3](https://github.com/Munna-Manoj/DS-MSP/commit/5a934a3ac0a5ac420a459db619d9f7355950a089))
* **web:** camera label and Save in folders on the Live camera page ([b67e447](https://github.com/Munna-Manoj/DS-MSP/commit/b67e4478c9e54d29aa9946f4b01158ef1892f4a1))
* **web:** lens check panel on the Live camera page ([67ba80b](https://github.com/Munna-Manoj/DS-MSP/commit/67ba80b683a56ac5f7c3623faa9c4f03753c7876))
* **web:** Live camera page in the Studio setup ([07b3bd9](https://github.com/Munna-Manoj/DS-MSP/commit/07b3bd91d8f487e9ace2d9113fb1e857c32aafe8))


### Bug Fixes

* **adapt:** fit a pinhole target only over a field of view it can represent ([e3c1d6a](https://github.com/Munna-Manoj/DS-MSP/commit/e3c1d6aa94b739206b256ce8adf68f56b2307409))
* **audit:** measure periphery coverage in viewing angle ([e0b6a41](https://github.com/Munna-Manoj/DS-MSP/commit/e0b6a41624f4fb4db850cb99a877d44abca07a89))
* **calib:** seed single-camera calibration like a rig camera ([9dcf969](https://github.com/Munna-Manoj/DS-MSP/commit/9dcf969af9ffe53b0ae22265643af7277a8ae689))
* **io:** draw a converted pinhole lens only within its valid angle ([758be9a](https://github.com/Munna-Manoj/DS-MSP/commit/758be9ae62feb1ca74db75daeaad6d0f23f856a0))
* **report:** fail a fit whose median passes but whose p95 tail is large ([69fcf0d](https://github.com/Munna-Manoj/DS-MSP/commit/69fcf0dab2ad117a6359e7732292c26340139019))
* **rig:** one camera with a fixed lens no longer crashes the uncertainty step ([ebbc684](https://github.com/Munna-Manoj/DS-MSP/commit/ebbc6842f9003b630e9993d979027e7618fa75a2))
* **rig:** refuse structure_mode free on a single-board target ([a4f7c35](https://github.com/Munna-Manoj/DS-MSP/commit/a4f7c35d2e22d89a2c18df015ba156bab721c0c2))
* **rig:** the lens split check relearns the board shape on each half ([d1a8447](https://github.com/Munna-Manoj/DS-MSP/commit/d1a8447c7023781eb6f81d27bfa164c73efd3431))
* **studio:** board checks detect with the calibration's ChArUco setting ([65969df](https://github.com/Munna-Manoj/DS-MSP/commit/65969dffd7ba733c49e0f1328f6a9bcefd5ec5fb))
* **studio:** hide the camera-uncertainty control for one camera; test saved lenses on an older DS-MSP ([192a587](https://github.com/Munna-Manoj/DS-MSP/commit/192a587f27e2229a2731b32a726c9f332dc7d203))
* **studio:** keep every new live view by the earlier view-diversity rule ([490ca49](https://github.com/Munna-Manoj/DS-MSP/commit/490ca4991fe2e51940c1e139ecb8b669055c4b7f))
* **studio:** keep how each starting lens was chosen, and refuse saved lenses on an older DS-MSP ([ef7fbcc](https://github.com/Munna-Manoj/DS-MSP/commit/ef7fbcc571f58154fc2fd58d0377fa302953d5ba))
* **studio:** keep live suggestions inside the image circle ([7b5d2d7](https://github.com/Munna-Manoj/DS-MSP/commit/7b5d2d7afff794876785cf6c1191f29448e91fad))
* **studio:** open a live camera in its current mode and reject mis-sized frames ([b33967a](https://github.com/Munna-Manoj/DS-MSP/commit/b33967a6c4cb8fb5f38a763c392e6e256ee05d5f))
* **studio:** reconnect a reloaded Live page to its session ([c7a5bfc](https://github.com/Munna-Manoj/DS-MSP/commit/c7a5bfcbadbb2bdd744a7d88424c2979c6069d88))
* **studio:** stop the live preview thread spinning when no page watches ([fe8f799](https://github.com/Munna-Manoj/DS-MSP/commit/fe8f799bd7419dedacc1c4139c3ba63f6d649da6))
* **web:** show the live view and the coverage side by side ([4de8454](https://github.com/Munna-Manoj/DS-MSP/commit/4de8454f9c45147f767886d843d5e8c61f841ba9))


### Performance

* **studio:** stream the live preview and draw it apart from the analysis ([fedb89f](https://github.com/Munna-Manoj/DS-MSP/commit/fedb89f55df0e270f4b38dcc658af09159d404a7))


### Refactoring

* **calib:** share the rig per-camera seed through calib.camera_seed ([2834d35](https://github.com/Munna-Manoj/DS-MSP/commit/2834d354ba1c7ba7a12598c77c3dcd020995d737))


### Documentation

* **adr:** ADR-0037 runs every camera count through the rig core ([83ac1a4](https://github.com/Munna-Manoj/DS-MSP/commit/83ac1a4a8e372221f4aca6ca8994b5cf0b953d02))
* **adr:** record ADR-0037 unified calibration contract ([a112453](https://github.com/Munna-Manoj/DS-MSP/commit/a112453b8cab64ea514d41f7fe8d18e72e76a6c4))
* **process:** plan the Studio intrinsics job and calibration-kind flow ([30c875f](https://github.com/Munna-Manoj/DS-MSP/commit/30c875f2eb6b27e658d85ff255109ab2a883cb11))
* **rig:** FR-RIG-037 and ADR-0041 for the strict camera-group bridge ([42894b3](https://github.com/Munna-Manoj/DS-MSP/commit/42894b39fbe5627413da9d7b644be2835cda2423))
* **studio:** describe saving and reopening a converted lens ([51309f6](https://github.com/Munna-Manoj/DS-MSP/commit/51309f68ee509db0cba8fd6fd139ed8980786084))

## [0.28.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.28.0...v0.28.1) (2026-11-17)


### Bug Fixes

* **ldc:** size the table and output blocks for the TI board ([c3b9b7b](https://github.com/Munna-Manoj/DS-MSP/commit/c3b9b7b5565a576ab6df8dcf3c194a186b38079f))
* **ldc:** write the mesh in the layout the TI LDC driver reads ([fe6b982](https://github.com/Munna-Manoj/DS-MSP/commit/fe6b98235effc114b8735cd8493ed8758df69ace))
* **ldc:** write the mesh, table and block sizes the TI LDC driver needs ([e18ca84](https://github.com/Munna-Manoj/DS-MSP/commit/e18ca84ffbb80fd86b4b11a32bb9bff6c60befc6))

## [0.28.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.27.0...v0.28.0) (2026-11-11)


### Features

* **export:** write LDC meshes and Isaac LUTs for every camera, during calibration or from a camera file ([ab63f1a](https://github.com/Munna-Manoj/DS-MSP/commit/ab63f1a3efe676821d33fd75a69aa33eb971dd88))
* **studio:** export LDC meshes and Isaac LUTs for every camera, and see them at work ([8bbf863](https://github.com/Munna-Manoj/DS-MSP/commit/8bbf86353ab42473d22eb4332db4a0ac26eed761))
* **studio:** export LDC meshes and Isaac LUTs, and see each camera's mesh and LUT at work ([aab57cf](https://github.com/Munna-Manoj/DS-MSP/commit/aab57cf918ca8b5c4c178a45ece4286eabfa8d07))


### Documentation

* describe LDC and Isaac LUT export, the folder layout and its measured error ([bfcc9e2](https://github.com/Munna-Manoj/DS-MSP/commit/bfcc9e28a904bde14548949acab11d493500f2e5))

## [0.27.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.26.1...v0.27.0) (2026-11-11)


### Features

* leave chosen photos out of a calibration, from the result page ([7229dfa](https://github.com/Munna-Manoj/DS-MSP/commit/7229dfaeb229887768a9a1e4bd2efe82b812eecd))
* **rig:** let structure_mode bend act on a single board ([ad03c37](https://github.com/Munna-Manoj/DS-MSP/commit/ad03c37d4bc9c52c4199adbd75d582f9bba054e3))
* **studio:** ask whether the board is flat, and state the measured bow ([733396c](https://github.com/Munna-Manoj/DS-MSP/commit/733396c82241716fb26d2f54d9cc1deca4aef2f6))
* **studio:** browse any folder, name each board, and explain facing cameras ([4c2089d](https://github.com/Munna-Manoj/DS-MSP/commit/4c2089d523da058635798707263a34ba1312ec5d))
* **studio:** check lens types and lens files against saved detections ([616d344](https://github.com/Munna-Manoj/DS-MSP/commit/616d344657c7af264736f5204d112bae3026987d))
* **studio:** check lens types and lens files against the photos, and reuse earlier detections ([664cff2](https://github.com/Munna-Manoj/DS-MSP/commit/664cff23c215607f9e29896190ff5d73300bf001))
* **studio:** draw the marker against its square, and measure the ratio in the photos ([56d3440](https://github.com/Munna-Manoj/DS-MSP/commit/56d34406ec65747fceabffbfc6ab1ca98e9e8bdb))
* **studio:** give the photo-error bars a pixel scale ([9e1520d](https://github.com/Munna-Manoj/DS-MSP/commit/9e1520d9ff056493b1c1a7d70c0083571b2aaf28))
* **studio:** guide the setup step by step and show the gap to the precision needed ([898a11e](https://github.com/Munna-Manoj/DS-MSP/commit/898a11e90832b281307502503b0e77c90ce3fc57))
* **studio:** rebuild the setup page around the user's own photos ([cbdb130](https://github.com/Munna-Manoj/DS-MSP/commit/cbdb1304e5d388d580f4fd35450d0c2a60f67a6a))
* **studio:** set up and run a rig calibration from the browser ([37336b0](https://github.com/Munna-Manoj/DS-MSP/commit/37336b0d34b46ccc7ff6e1de9c3543d1bc260b6e))
* **studio:** set up, run and repeat rig calibrations in the browser ([43ad66a](https://github.com/Munna-Manoj/DS-MSP/commit/43ad66add1ef1f4ec655615f7d551ae093a9361d))
* **studio:** show a result on its own photos, in 3D and as a measurement ([3b15f99](https://github.com/Munna-Manoj/DS-MSP/commit/3b15f99c9229156718396ca286812e821a295056))
* **studio:** show what the target-shape, outlier-band and check settings do ([fea25ff](https://github.com/Munna-Manoj/DS-MSP/commit/fea25ffd838a883e94f74b178c1506a2821652db))
* **studio:** start from a config, saved detections or a result, and repeat a run exactly ([b44e3bb](https://github.com/Munna-Manoj/DS-MSP/commit/b44e3bbcf1c74939cd2dec33534af29d21992b53))


### Bug Fixes

* **studio:** answer a chosen file where it was chosen ([0334454](https://github.com/Munna-Manoj/DS-MSP/commit/03344546b5c7eebd6ad94717d91cea322505f0ce))
* **studio:** take the number of a single board, and keep a page usable when a view fails ([3c7ae40](https://github.com/Munna-Manoj/DS-MSP/commit/3c7ae4099a3ece38adf071242684cb2aea846c5f))


### Documentation

* **rig:** document boards_index for one board and structure_mode ([23fa4e2](https://github.com/Munna-Manoj/DS-MSP/commit/23fa4e279ee7a6f423614f4b4979a6a08b6a8cd1))
* **studio:** describe setting up and running a calibration in Studio ([f1817b3](https://github.com/Munna-Manoj/DS-MSP/commit/f1817b3ac029704055c52a7c82d9167b456e1bbb))

## [0.26.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.26.0...v0.26.1) (2026-11-09)


### Documentation

* **studio:** describe remote use without naming a server or data path ([d5dff33](https://github.com/Munna-Manoj/DS-MSP/commit/d5dff339310244651984da4aa2b20b9a88d8579b))

## [0.26.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.25.0...v0.26.0) (2026-11-09)


### Features

* **studio:** add DS-MSP Studio, a browser view of rig results with a verdict and next steps ([34b7bde](https://github.com/Munna-Manoj/DS-MSP/commit/34b7bde38a2ccab3a26419518249745907f70c37))

## [0.25.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.24.0...v0.25.0) (2026-11-09)


### Features

* **rig:** write per-corner residuals, lens sigma grids and board flatness ([52bb6c4](https://github.com/Munna-Manoj/DS-MSP/commit/52bb6c40b96e18b73cc9f1c2dda638da8c08afe8))
* **rig:** write per-corner residuals, lens sigma grids and board flatness ([28b730f](https://github.com/Munna-Manoj/DS-MSP/commit/28b730fa895942010b21c80efa29bd35038014f9))


### Documentation

* **rig:** list the diagnostics files in the rig calibration guide ([33264ec](https://github.com/Munna-Manoj/DS-MSP/commit/33264ecbfc9ec7f8df80420967bfed3dc162ce63))

## [0.24.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.23.1...v0.24.0) (2026-11-08)


### Features

* **rig:** check every camera's lens and make the audit's findings visible ([8fe0afb](https://github.com/Munna-Manoj/DS-MSP/commit/8fe0afb7da8b83d6ce29548418e4e5d6f64aa5f3))
* **rig:** check every camera's lens and make the audit's findings visible ([7a9eb00](https://github.com/Munna-Manoj/DS-MSP/commit/7a9eb003993ad05e83f364f2693a3daad48c9427))


### Bug Fixes

* **rig:** split the lens cross-check into frame blocks and make it opt-in ([b431d52](https://github.com/Munna-Manoj/DS-MSP/commit/b431d520a16293688bfe80338041c777f1712922))


### Performance

* **covariance:** form the per-frame Gram products with BLAS ([2039dbc](https://github.com/Munna-Manoj/DS-MSP/commit/2039dbc08a0f8f94280cb2bf515103154b4f054e))

## [0.23.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.23.0...v0.23.1) (2026-11-06)


### Performance

* **audit:** cut rig calibration peak memory from up to 31 GB to under 1 GB ([c50663f](https://github.com/Munna-Manoj/DS-MSP/commit/c50663f5ba8e777f0e59cd7c873c03b457109714))
* **audit:** find weak directions from the block-arrowhead structure, never forming K x K ([cb9e209](https://github.com/Munna-Manoj/DS-MSP/commit/cb9e209d48fa861d5db6f50fc5b014979bcdaad7))
* **audit:** skip the full eigenvector matrix in the observability analysis ([2d8960d](https://github.com/Munna-Manoj/DS-MSP/commit/2d8960d0254b180abeeab9ed0e76f2d57e14a6f6))
* **audit:** take the observability spectra in place, holding one K x K matrix ([52355d0](https://github.com/Munna-Manoj/DS-MSP/commit/52355d0079678957bdcb180cea61563f7577a0d8))
* **core:** cut full-size copies in the observability eigen-analysis ([b4bb88d](https://github.com/Munna-Manoj/DS-MSP/commit/b4bb88db413af1f0d3536abe28d81fc9c40ad096))
* **rig:** build the audit's information matrix from per-observation blocks ([58e9bfe](https://github.com/Munna-Manoj/DS-MSP/commit/58e9bfe3394db98aeb7e01072e24e4025df3f088))
* **rig:** expand the sparse BA's shared Jacobian one group at a time ([dd2f6af](https://github.com/Munna-Manoj/DS-MSP/commit/dd2f6af1b64e94d35c142fe2c05f9f27293e5d81))


### Documentation

* **adr:** record the block-arrowhead observability audit (ADR-0032) ([725c6d7](https://github.com/Munna-Manoj/DS-MSP/commit/725c6d7a53ce6141c175aac337dd2011aba3c492))

## [0.23.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.22.6...v0.23.0) (2026-11-06)


### ⚠ BREAKING CHANGES

* **models:** DSPlusModel, OCamModel, the model names dsplus/ds+/ds_plus/ doublespheres_plus and ocam/ocam_calib/ocamcalib/scaramuzza, and the Kalibr camera_model values ds_plus and ocam are removed with no deprecation window. Calibrations saved with these models must be redone with kb, ds, ucm, eucm or radtan.

### Features

* **models:** remove the DS+ and OCam camera models ([#102](https://github.com/Munna-Manoj/DS-MSP/issues/102)) ([d4ece87](https://github.com/Munna-Manoj/DS-MSP/commit/d4ece87eb7d38ec137cb941d5f459c51535886a8))

## [0.22.6](https://github.com/Munna-Manoj/DS-MSP/compare/v0.22.5...v0.22.6) (2026-11-06)


### Bug Fixes

* **rig:** seed lenses from single boards instead of a pinhole bootstrap ([#100](https://github.com/Munna-Manoj/DS-MSP/issues/100)) ([6bec60f](https://github.com/Munna-Manoj/DS-MSP/commit/6bec60f1ca60f5bf450aa9d72640aee8dc3b2ba6))

## [0.22.5](https://github.com/Munna-Manoj/DS-MSP/compare/v0.22.4...v0.22.5) (2026-11-05)


### Bug Fixes

* **rig:** preserve supplied lenses and recover unsupported frames ([a7238e7](https://github.com/Munna-Manoj/DS-MSP/commit/a7238e70c56b41aeff3340884976c67ffff1e54a))
* **rig:** preserve supplied lenses and recover unsupported frames ([01866d3](https://github.com/Munna-Manoj/DS-MSP/commit/01866d328f17afee8ba424d6af470e5952317707)), closes [#96](https://github.com/Munna-Manoj/DS-MSP/issues/96)


### Documentation

* **rig:** clarify the supplied-model defects covered by ADR-0029 ([b0c00be](https://github.com/Munna-Manoj/DS-MSP/commit/b0c00bee019ea76ed90fedc1268e7e0db00546fc))
* **rig:** state the recognized-model validation boundary ([c572b8a](https://github.com/Munna-Manoj/DS-MSP/commit/c572b8a0878fd002027f4aae3ddc16972117a85e))

## [0.22.4](https://github.com/Munna-Manoj/DS-MSP/compare/v0.22.3...v0.22.4) (2026-11-05)


### Bug Fixes

* **rig:** stop reporting false success on diverged and lost cameras ([6aed1ae](https://github.com/Munna-Manoj/DS-MSP/commit/6aed1ae993bfac2491889a63ea313bc03de3cd8a))
* **rig:** stop reporting false success on diverged and lost cameras ([0adbe6a](https://github.com/Munna-Manoj/DS-MSP/commit/0adbe6a3c93f8dfdc65af7951ea49aa5307ca732))
* **rig:** treat a fit at rounding level as converged ([8ec6c44](https://github.com/Munna-Manoj/DS-MSP/commit/8ec6c4433b65478bd60fddefb95517798c174a62))


### Documentation

* **traceability:** regenerate matrix for the rounding-level test ([2a47d27](https://github.com/Munna-Manoj/DS-MSP/commit/2a47d27de34131fec5ee0fcc4055ea4127ec01c0))

## [0.22.3](https://github.com/Munna-Manoj/DS-MSP/compare/v0.22.2...v0.22.3) (2026-11-04)


### Bug Fixes

* **core:** treat the valid projection domain as a BA constraint ([b10a08b](https://github.com/Munna-Manoj/DS-MSP/commit/b10a08b015f6a25f28d6f6bd39eff86a8064e0e4))
* make the valid projection domain a bundle adjustment constraint ([63c8142](https://github.com/Munna-Manoj/DS-MSP/commit/63c814291e4c877c6d66a8ab2e4a2d8e31f35d4b))
* **models:** mark a point valid only where the projection is one-to-one ([d1e1eb9](https://github.com/Munna-Manoj/DS-MSP/commit/d1e1eb9900140169f0d850bf7de09b79bf74baba))

## [0.22.2](https://github.com/Munna-Manoj/DS-MSP/compare/v0.22.1...v0.22.2) (2026-10-27)


### Documentation

* warn that OCam does not determine camera roll in a rig ([ae9e560](https://github.com/Munna-Manoj/DS-MSP/commit/ae9e560250ac985edc21e08d1ab18cd3d06b3992))

## [0.22.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.22.0...v0.22.1) (2026-10-27)


### Bug Fixes

* **core:** hold bound parameters in the GNC-TLS solves too ([0f7de81](https://github.com/Munna-Manoj/DS-MSP/commit/0f7de815a3a48291926224df4419be204ece4356))
* **core:** hold bound parameters out of the LM step; mark DS+ experimental ([f0c5f4b](https://github.com/Munna-Manoj/DS-MSP/commit/f0c5f4b0eed376a5a7e6ae1d1b09b8aac8731d07))
* **core:** hold box-bound parameters out of the LM step ([cc92328](https://github.com/Munna-Manoj/DS-MSP/commit/cc923287d89c0c55f08c7d79cb1aaee363219270))


### Documentation

* mark DS+ as experimental, not for production ([fb774a1](https://github.com/Munna-Manoj/DS-MSP/commit/fb774a137c58a25a753340139ce2c6384d997299))

## [0.22.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.21.0...v0.22.0) (2026-10-26)


### Features

* **core:** statistical function-tolerance stop in schur_lm ([4225ab6](https://github.com/Munna-Manoj/DS-MSP/commit/4225ab66cf4fedcb41f251cb5340699f1323bf4b))

## [0.21.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.20.1...v0.21.0) (2026-10-26)


### Features

* **rig:** per-stage solver status in the acceptance file and a convergence gate ([d821826](https://github.com/Munna-Manoj/DS-MSP/commit/d821826e266be822f8225bd0d059fc0ff72b79d0))
* **rig:** per-stage solver status in the acceptance file and a convergence gate ([f8338a6](https://github.com/Munna-Manoj/DS-MSP/commit/f8338a68a7876b66251b145cc851d5eb794dc1a2))


### Bug Fixes

* **core:** judge convergence on the projected gradient at box bounds ([06d33b4](https://github.com/Munna-Manoj/DS-MSP/commit/06d33b40ef8079067ecf2af97f6477ac26fec5d7))

## [0.20.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.20.0...v0.20.1) (2026-10-25)


### Documentation

* **rig:** correct the repeatability figure in the real-data report ([b242dea](https://github.com/Munna-Manoj/DS-MSP/commit/b242dea08ed79789091d2859a6c6145be8a14cc2))

## [0.20.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.19.0...v0.20.0) (2026-10-25)


### Features

* **core:** solver termination status and numerical guard rails ([7060132](https://github.com/Munna-Manoj/DS-MSP/commit/706013297f0fa1b540ca18da4d6c02b0f01691ed))
* **core:** solver termination status and numerical guard rails ([783825c](https://github.com/Munna-Manoj/DS-MSP/commit/783825c9f1c9f3092b7dd9efc2cc0f535f3259e3))


### Documentation

* **rig:** add real-data evaluation against MC-Calib ([#78](https://github.com/Munna-Manoj/DS-MSP/issues/78)) ([a4c8488](https://github.com/Munna-Manoj/DS-MSP/commit/a4c848805087e7496a382697cfb6aa26e4517761))

## [0.19.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.18.0...v0.19.0) (2026-10-24)


### Features

* **rig:** joint rigid target refinement and production acceptance [stack 4/5] ([#74](https://github.com/Munna-Manoj/DS-MSP/issues/74)) ([e7193be](https://github.com/Munna-Manoj/DS-MSP/commit/e7193be74658f88016ce03d5e07ed26f104c2bdc))


### Bug Fixes

* **detect:** pixel-centre corners, strict frame association, SB grid gate ([18b5333](https://github.com/Munna-Manoj/DS-MSP/commit/18b533330605e1e2ec628e00e0e422e8403d054f))
* harden calibration observations and acceptance gates ([e19fbd2](https://github.com/Munna-Manoj/DS-MSP/commit/e19fbd227c682b6927d38d7f3bdf4ceb085411c5))


### Performance

* **rig:** sparse pose-only stage and vectorised bundle adjustment [stack 5/5] ([#75](https://github.com/Munna-Manoj/DS-MSP/issues/75)) ([7a5f19c](https://github.com/Munna-Manoj/DS-MSP/commit/7a5f19c22667d93035190744782da190685077a6))

## [0.18.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.17.1...v0.18.0) (2026-10-24)


### Features

* **rig:** add attributable calibration run manifests ([b923b15](https://github.com/Munna-Manoj/DS-MSP/commit/b923b155dcaf45701e450a3e359dc74bdb2793dd))
* **rig:** add truthful full-pose accuracy metrics ([a42cb51](https://github.com/Munna-Manoj/DS-MSP/commit/a42cb5100e614a76d9f8db0fefad00f5eaef0d9b))


### Bug Fixes

* **rig:** clarify replay manifest paths ([090c681](https://github.com/Munna-Manoj/DS-MSP/commit/090c6814a24934dbf1a836cbcb1ae0785a63f6f0))


### Documentation

* **rig:** add reproducibility workflow guide ([e7f3354](https://github.com/Munna-Manoj/DS-MSP/commit/e7f33545e3ce8d04faf5bc7c6a1162b35f65cffe))

## [0.17.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.17.0...v0.17.1) (2026-10-23)


### Bug Fixes

* **isaac-sim:** pixel-centre LUT maps and a full-field culling cone ([b5f68b2](https://github.com/Munna-Manoj/DS-MSP/commit/b5f68b27e8bd364e933bf2d9049f167c7637ecd5))

## [0.17.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.16.0...v0.17.0) (2026-10-08)


### Features

* **core:** add se3_adjoint; fix so3_right_jacobian docstring ([09bb06e](https://github.com/Munna-Manoj/DS-MSP/commit/09bb06e6a0e1864d5b21cb58c8b407b763d85e33))

## [0.16.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.15.0...v0.16.0) (2026-09-17)


### Features

* **interop:** make TI LDC mesh export model-agnostic (any CameraModel) ([47e9482](https://github.com/Munna-Manoj/DS-MSP/commit/47e9482baddd318d0c257c7d7096142f45a247bb))

## [0.15.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.14.0...v0.15.0) (2026-09-17)


### Features

* **interop:** export any camera model as an Isaac Sim lens-distortion LUT ([41a3a7a](https://github.com/Munna-Manoj/DS-MSP/commit/41a3a7a4fdcdd476816581a5794cd6457eed9c65))

## [0.14.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.13.0...v0.14.0) (2026-08-08)


### Features

* **pnp:** add deterministic bearing GNC-TLS robust pose ([0a9778b](https://github.com/Munna-Manoj/DS-MSP/commit/0a9778b519e392c927931cb023b54b81c5a72180))
* **pnp:** make pose estimation full-sphere end to end ([28ff9cf](https://github.com/Munna-Manoj/DS-MSP/commit/28ff9cfe366cbc440ce6e41d951a207baa29dda6))
* **rig:** calibration trust layer — observability audit, optimality certificate, full report deliverable ([bfe6dd8](https://github.com/Munna-Manoj/DS-MSP/commit/bfe6dd8b126fc8adf5673c543dbda6003ac5428b))


### Bug Fixes

* **adapt:** require fit quality for conversion convergence ([01436e6](https://github.com/Munna-Manoj/DS-MSP/commit/01436e6aeb71d9656e3dd7e906b50d0083816fec))
* **calib:** canonicalize ChArUco coordinates across OpenCV ([0fc789b](https://github.com/Munna-Manoj/DS-MSP/commit/0fc789b6cc333320940baf6380b7cf152d5e830d))
* **ci:** avoid nested pools in nightly slow tests ([2db1506](https://github.com/Munna-Manoj/DS-MSP/commit/2db15060426fdeb6811147526f065f43344a13f4))
* **ci:** shard hosted nightly slow suite ([d3c1727](https://github.com/Munna-Manoj/DS-MSP/commit/d3c172758d4ea29a2b06a469dd949bc4503e4cb8))
* **core:** stabilize NumPy-only Cholesky solves ([e787d3f](https://github.com/Munna-Manoj/DS-MSP/commit/e787d3f0e25ac4c219920f9b222ffdb3653e617d))
* **pnp:** preserve supported RANSAC hypotheses after refit ([f727a32](https://github.com/Munna-Manoj/DS-MSP/commit/f727a3273714860992fb1425f864be1a9f01dc63))
* **rig:** preserve corrective influence in front-end calibration ([df24930](https://github.com/Munna-Manoj/DS-MSP/commit/df24930f3aa601f8e3c672e47d1f0fa1e336d3fc))
* **rig:** project refined poses back onto SO(3) ([24f2e84](https://github.com/Munna-Manoj/DS-MSP/commit/24f2e84dd881a6b33069f0f8e3f573bf5322ca65))


### Documentation

* **learn:** add a fisheye loop-closure companion ([ff09120](https://github.com/Munna-Manoj/DS-MSP/commit/ff091207dfe98cdb24336cb84b95b0cd9f1006e9))
* **process:** align verification guidance with active CI ([1bc85ac](https://github.com/Munna-Manoj/DS-MSP/commit/1bc85ac3881e0c14ab3c33ec4873b019acde0540))
* strengthen the writing guide ([7fdfe5d](https://github.com/Munna-Manoj/DS-MSP/commit/7fdfe5d3bacf3d2b92d72f8981bf82ffc4a48b58))

## [0.13.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.12.0...v0.13.0) (2026-07-19)


### Features

* **core:** frame-clustered sandwich covariance for parameter uncertainty ([dc9e169](https://github.com/Munna-Manoj/DS-MSP/commit/dc9e169d9325861884da29b4fb1e1bebf69b8090))
* **core:** M-estimator sandwich covariance for calibration reports ([3834cb3](https://github.com/Munna-Manoj/DS-MSP/commit/3834cb36dd27ad0270b3c5477e33223996fcb0d0))
* **rig:** frame-clustered covariance reporting; remove disproven studentize stack; restore NumPy-only core ([c447571](https://github.com/Munna-Manoj/DS-MSP/commit/c4475719ee9d2b9f470a474b69a4a7a47c8157a6))
* **rig:** opt-in clustered covariance reporting; make noise_bound configurable ([1ab7a52](https://github.com/Munna-Manoj/DS-MSP/commit/1ab7a5265c93826f1575bcd24b5316160b134af0))


### Bug Fixes

* **calib:** make ChArUco parity test convention-aware for OpenCV 5's half-pixel shift ([f71e16a](https://github.com/Munna-Manoj/DS-MSP/commit/f71e16a3f63e61145928e55c3eb402847e6995d2))
* **core:** restore NumPy-only core — replace scipy solve_triangular with a Cholesky-solve helper ([7f549d2](https://github.com/Munna-Manoj/DS-MSP/commit/7f549d26ee64590079e9586a04c0c749f61ecc9b))
* **tests:** satisfy ruff E731 in test_covariance.py helper lambdas ([f50cb83](https://github.com/Munna-Manoj/DS-MSP/commit/f50cb83a7ed03cdedc0173b406e47d928b3d207f))


### Documentation

* make experiment references self-contained (no local-only paths in tracked files) ([c4eefb0](https://github.com/Munna-Manoj/DS-MSP/commit/c4eefb00e07bfb9820c02c457d287dbdc9719cca))
* neutral, self-contained ADR-0014/0015 phrasing for publication ([9e8f9fc](https://github.com/Munna-Manoj/DS-MSP/commit/9e8f9fc4f05c39cc41ea8b1c69a330f951fe951c))
* **process:** ADR-0014 rejected (studentize), ADR-0015 clustered-only covariance ([8c41b71](https://github.com/Munna-Manoj/DS-MSP/commit/8c41b71f148a468816821fbe33f357ef20d49028))
* remove external-repo references from tracked files ([f2ead38](https://github.com/Munna-Manoj/DS-MSP/commit/f2ead38fa447f889eb7df2d6d4b14acf850f999b))

## [0.12.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.11.1...v0.12.0) (2026-07-13)


### Features

* **rig:** robust reporting + robust live-view depth for down-weighted outliers ([cfe3385](https://github.com/Munna-Manoj/DS-MSP/commit/cfe3385c8646344dbc4d8b3fcffaa09c304da05d))


### Bug Fixes

* **rig:** reject gross-outlier board detections via ransac_threshold gate ([22e3b02](https://github.com/Munna-Manoj/DS-MSP/commit/22e3b0210660d37abd170dd9589bbab2a8599481))
* **rig:** robust gross-outlier handling for board detections (FR-RIG-018) ([070531c](https://github.com/Munna-Manoj/DS-MSP/commit/070531c171b3e40f41df00b1d62034cbbf708f26))

## [0.11.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.11.0...v0.11.1) (2026-07-11)


### Bug Fixes

* **docs:** remove stray file from docs/; add CI top-level allowlist g… ([e689980](https://github.com/Munna-Manoj/DS-MSP/commit/e689980a4cec35fc2c366c036bb21c65375df224))
* **docs:** remove stray file from docs/; add CI top-level allowlist gate (NFR-DOCS-003) ([1ba925b](https://github.com/Munna-Manoj/DS-MSP/commit/1ba925b455feaa4e0711b63918c68ab43d222f1d))

## [0.11.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.10.0...v0.11.0) (2026-07-08)


### Features

* **rig:** multi-object merge — calibrate non-overlapping rigs via hand-eye ([c373c32](https://github.com/Munna-Manoj/DS-MSP/commit/c373c32b6ba4f354108966d6f2e212cdeb5f7a90))


### Bug Fixes

* **rig:** multi-object merge for non-overlapping rigs (FR-RIG-017, ADR-0011) ([a04f6cc](https://github.com/Munna-Manoj/DS-MSP/commit/a04f6cccd02dd971d3d47a3068570fcbf5255e97))
* **rig:** rebind live-view scene after object merge; close SEMS gate for FR-RIG-017 ([47effd2](https://github.com/Munna-Manoj/DS-MSP/commit/47effd219b934a7ab7f4b08c0c29c645f6af7a27))

## [0.10.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.9.1...v0.10.0) (2026-07-06)


### ⚠ BREAKING CHANGES

* **license:** the project is no longer available under PolyForm-Noncommercial for any part of the library — everything, including DS+ and the robust engine, is plain MIT.

### Features

* **rig:** embed a real pond-replay of rig calibration in the guide ([a6caa9e](https://github.com/Munna-Manoj/DS-MSP/commit/a6caa9e0f7fc012a6114996d8ac2c05c239467a7))


### Bug Fixes

* **docs:** point ADR-0009/0010 references at GitHub, not excluded paths ([51094a5](https://github.com/Munna-Manoj/DS-MSP/commit/51094a5fccd378902177f3a06c34ee0dabffeeb1))
* **rig:** stop _try_load_object silently reusing a stray save_path object ([90592ac](https://github.com/Munna-Manoj/DS-MSP/commit/90592ace25c06469ed542c2b02610e5c870aa279))
* **tests:** make docs_src float-noise assertions platform-robust ([41b282d](https://github.com/Munna-Manoj/DS-MSP/commit/41b282d4661fc15795a85d8756238674036e266c))
* **tests:** make remaining docs_src float-noise assertions platform-robust ([ef0e89a](https://github.com/Munna-Manoj/DS-MSP/commit/ef0e89ad784b593390206eb1358d69d3c7fcd55a))
* **tests:** make remaining docs_src float-noise assertions platform-robust ([18a93d3](https://github.com/Munna-Manoj/DS-MSP/commit/18a93d3471d5c3c49bb6b4c3cc7896212c943a02))


### Documentation

* docs_src/ scaffolding + governance, math-formatting house rule ([abc7f36](https://github.com/Munna-Manoj/DS-MSP/commit/abc7f3690402b0952595247b813e240751ab5112))
* **style:** adopt Typer's exact palette, typography, and admonition syntax ([1ec66b0](https://github.com/Munna-Manoj/DS-MSP/commit/1ec66b0060e7d04edde2fc49130de86478d5fa7c))
* **style:** fix inline math and long paragraphs in two-view geometry chapter ([97ac2ee](https://github.com/Munna-Manoj/DS-MSP/commit/97ac2ee491452da0a38b51836c0da60c721a1847))
* **style:** Phase C — restyle all 10 Learn-track pages to Typer format ([460a140](https://github.com/Munna-Manoj/DS-MSP/commit/460a14050bc7768e5cfdffb88abe6116a09f0953))
* **style:** Phase D — restyle all How-to (7) + Explain (6) pages to Typer format ([a7dcb70](https://github.com/Munna-Manoj/DS-MSP/commit/a7dcb70a17df3f6cde31109dc33cceca7d336956))
* **style:** Phase E — restyle root guides, docs/index.md, and README.md ([0f32e52](https://github.com/Munna-Manoj/DS-MSP/commit/0f32e525ceaffe034e461c712095b970639f624d))
* **style:** split paragraphs over the 40-word house limit ([c31fc22](https://github.com/Munna-Manoj/DS-MSP/commit/c31fc2286d488d323bf0578736e2b97bfc1759e0))
* **style:** wire up Termynal animated-terminal blocks ([bdb7483](https://github.com/Munna-Manoj/DS-MSP/commit/bdb74835e0ee2aa6702322e2aba974c20f3a0423))
* Typer-style restyle + rig calibration fixes and live pond-replay demo ([c6364a3](https://github.com/Munna-Manoj/DS-MSP/commit/c6364a3c59c3d129ea4581e7e70ccc435f3dfe64))
* update for EUCM+ removal and MIT relicense ([21afc65](https://github.com/Munna-Manoj/DS-MSP/commit/21afc653e14eba61a6ca826adddf74cadf2f34cc))


### Chores

* **license:** relicense DS-MSP to plain MIT ([5f1b24a](https://github.com/Munna-Manoj/DS-MSP/commit/5f1b24a814ef9c7937c0cf270581e9ae9debd36d))

## [Unreleased]

### ⚠ BREAKING CHANGES

* **models:** remove the EUCM+ camera model — `EUCMPlusModel`, the `"eucmplus"`/`"eucm+"` registry aliases, and Kalibr `eucm_plus` I/O are gone (ADR-0010).
* **license:** relicense the whole project to plain MIT — drops the PolyForm Noncommercial 1.0.0 tier that previously covered DS+ and the robust calibrate/convert engine (ADR-0010).

## [0.9.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.9.0...v0.9.1) (2026-07-05)


### Bug Fixes

* **ci:** add .nojekyll to the merged Pages artifact; retrigger a stuck deploy ([#44](https://github.com/Munna-Manoj/DS-MSP/issues/44)) ([7421759](https://github.com/Munna-Manoj/DS-MSP/commit/7421759696e5e54de3157f2e5ccfe63acb03135e))

## [0.9.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.8.0...v0.9.0) (2026-07-01)


### Features

* ship the multi-camera rig (robust-by-default), RANSAC PnP, task-oriented README ([#41](https://github.com/Munna-Manoj/DS-MSP/issues/41)) ([b5f4cae](https://github.com/Munna-Manoj/DS-MSP/commit/b5f4caea585746478b1870b363169b1fe8b9ee4c))

## [0.8.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.7.1...v0.8.0) (2026-06-29)


### Features

* **rig:** MC-Calib-compatible intrinsics handling, keypoints reuse, docs + SEMS ([#38](https://github.com/Munna-Manoj/DS-MSP/issues/38)) ([4dc33b0](https://github.com/Munna-Manoj/DS-MSP/commit/4dc33b02557d82961fc45ca9f9c0aa24c8ef0cd8))

## [0.7.1](https://github.com/Munna-Manoj/DS-MSP/compare/v0.7.0...v0.7.1) (2026-06-29)


### Documentation

* **learn:** measurable camera-model evaluation framework + EUCM⁺/DS⁺/KB case study ([#35](https://github.com/Munna-Manoj/DS-MSP/issues/35)) ([04b8026](https://github.com/Munna-Manoj/DS-MSP/commit/04b80266628fde2735a4405ce27114a2b9676fc8))

## [0.7.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.6.0...v0.7.0) (2026-06-28)


### ⚠ BREAKING CHANGES

* **release:** DS+ and EUCM+ are no longer MIT-licensed — from 0.7.0 they are PolyForm Noncommercial 1.0.0 (noncommercial use only, with attribution to Munna-Manoj). Commercial use of DS+/EUCM+ requires a separate license. The rest of the library stays MIT.

### Features

* **calib:** model-aware multi-start auto-init + robustness test suite (NFR-NUM-006) ([8db0f46](https://github.com/Munna-Manoj/DS-MSP/commit/8db0f46a2dc86d85cd277b6b769a0834273b7873))
* **calib:** robust-by-default calibrate() — two-fold seeding, auto-scale, honest stats ([fb4d263](https://github.com/Munna-Manoj/DS-MSP/commit/fb4d2637a0a5db10705c5599a4ce052b67e8d045))


### Bug Fixes

* **adapt:** deterministic shape-parameter sweep in convert() (ADR-0007, NFR-NUM-007) ([e99af32](https://github.com/Munna-Manoj/DS-MSP/commit/e99af32f3b57e90b0e182fdb0a587dcda3c9ac30))
* **calib:** pose seeding no longer crashes on sparse/degenerate views ([1a54ceb](https://github.com/Munna-Manoj/DS-MSP/commit/1a54cebb17ffa71e48e48b9a90466b6fa520a26e))
* **core:** type annotations in robust.py for the typed-core mypy gate ([afc3529](https://github.com/Munna-Manoj/DS-MSP/commit/afc352963c58358d66c28e6d981a0c78b9e78cc9))
* **docs:** correct license attribution and test counts for 0.7.0 publication ([bbd7933](https://github.com/Munna-Manoj/DS-MSP/commit/bbd79333eae1f624fc349622ad312560db90a564))
* **lint:** clear pre-existing ruff debt in rig/io/scripts ([758ac62](https://github.com/Munna-Manoj/DS-MSP/commit/758ac628337a64f6f8ebbf64f2b56f0fac8ffd24))
* **process:** address leak-guard audit of the SEMS docs ([863e246](https://github.com/Munna-Manoj/DS-MSP/commit/863e2466c620cf19691e27c12b7b6988ddd24333))
* **rig:** remove pre-existing publication leaks from rig content ([075af65](https://github.com/Munna-Manoj/DS-MSP/commit/075af6540550c3882b4c07cdb48e9ea9e21b8ee1))
* **tests:** put repo root on sys.path for cross-package test helpers ([8c8db2f](https://github.com/Munna-Manoj/DS-MSP/commit/8c8db2f3db6dac71af79742a417a38299ad2425c))


### Documentation

* **process:** SEMS P2–P3 — architecture description, ADRs, SRS, interfaces ([a1b0f36](https://github.com/Munna-Manoj/DS-MSP/commit/a1b0f36dabb78e1780dc3a5d7a03bf2e91cb3140))
* **process:** SEMS P4–P5 — QA/V&V, DoD, CI/CD, management process, playbooks ([c49a1f4](https://github.com/Munna-Manoj/DS-MSP/commit/c49a1f4df41b45400e4388de3fc713bea419a9c5))
* **process:** SEMS P6 — contribution wiring, governance CI job, handbook ([a0c4131](https://github.com/Munna-Manoj/DS-MSP/commit/a0c4131a803439026b1e197e8f0e1c27a080cba3))


### Chores

* **release:** prepare 0.7.0 — dual-license DS+/EUCM+, descope rig to 0.8.0 ([c3c72b5](https://github.com/Munna-Manoj/DS-MSP/commit/c3c72b5ecd033b38a0e2144bfaa5a82fcdb4d933))

## [0.6.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.5.0...v0.6.0) (2026-06-27)


### Features

* **models:** add DS+ and EUCM+ closed-form-invertible camera models ([#28](https://github.com/Munna-Manoj/DS-MSP/issues/28)) ([8c9d519](https://github.com/Munna-Manoj/DS-MSP/commit/8c9d51918abfe8d07b59ecbf1239f292c4a8d21e))
* **web:** interactive multi-model camera studio + Pages deploy ([4940cac](https://github.com/Munna-Manoj/DS-MSP/commit/4940cac540ef1b3837e0547e95f3e1e2063827e9))
* **web:** interactive multi-model camera studio + Pages deploy ([771d3da](https://github.com/Munna-Manoj/DS-MSP/commit/771d3daa624d12dd85c44903dfa4db737a22698c))


### Bug Fixes

* **web:** add DS+/EUCM+ projection formulas to the play stepper ([#30](https://github.com/Munna-Manoj/DS-MSP/issues/30)) ([3e23216](https://github.com/Munna-Manoj/DS-MSP/commit/3e2321603afeb8be826e861ac04edb5b26fc02d0))
* **web:** upright synthesized image + clearer projection-step animation ([#29](https://github.com/Munna-Manoj/DS-MSP/issues/29)) ([fcd733e](https://github.com/Munna-Manoj/DS-MSP/commit/fcd733ee5fd6347e31ede2729c460fa6b7ec76ab))


### Documentation

* calibration how-to + reframe DS-MSP as a spherical-camera platform ([#32](https://github.com/Munna-Manoj/DS-MSP/issues/32)) ([d44ba49](https://github.com/Munna-Manoj/DS-MSP/commit/d44ba49b03befa928de8e4ee7bcdd5733bcfabde))
* Double Sphere GIFs show both image planes, slower & smoother ([#31](https://github.com/Munna-Manoj/DS-MSP/issues/31)) ([997b390](https://github.com/Munna-Manoj/DS-MSP/commit/997b39012124f6a49b5e109f01ea6e86ab1c9e6c))
* keep the public tree developer-facing; move internal notes local-only ([#33](https://github.com/Munna-Manoj/DS-MSP/issues/33)) ([de1517b](https://github.com/Munna-Manoj/DS-MSP/commit/de1517b14ce9a4c97d087391b420f3d1b993613f))
* remove internal/conversational content from public docs ([#24](https://github.com/Munna-Manoj/DS-MSP/issues/24)) ([f00f413](https://github.com/Munna-Manoj/DS-MSP/commit/f00f4134da795a965d680e1dbd599481646c3965))

## [0.5.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.4.0...v0.5.0) (2026-06-21)


### Features

* **io:** ecosystem interop — COLMAP + nerfstudio export/read ([#20](https://github.com/Munna-Manoj/DS-MSP/issues/20)) ([f46f080](https://github.com/Munna-Manoj/DS-MSP/commit/f46f08020f2f10d0c839e46283fbe57a7629c2f3))
* **vo:** Tier 2 — monocular VO core + ATE/RPE evaluation toolkit ([#22](https://github.com/Munna-Manoj/DS-MSP/issues/22)) ([eb6448c](https://github.com/Munna-Manoj/DS-MSP/commit/eb6448c5260751d764bbe009974b514468ac189b))


### Documentation

* SLAM/VIO roadmap planning notes ([#23](https://github.com/Munna-Manoj/DS-MSP/issues/23)) ([ba1d95d](https://github.com/Munna-Manoj/DS-MSP/commit/ba1d95dbd7e90c721fb8ba70bb93ec7a1d568500))
* roadmap Tiers 2–4 (VO · VIO · external 3D-reconstruction) + finish Tier 1 ([#19](https://github.com/Munna-Manoj/DS-MSP/issues/19)) ([e638082](https://github.com/Munna-Manoj/DS-MSP/commit/e638082211b3cefc45fef6551b0ce696bdf9b29b))

## [0.4.0](https://github.com/Munna-Manoj/DS-MSP/compare/v0.3.0...v0.4.0) (2026-06-21)

**Tier-1 — from one calibrated camera to 3D structure.** This release adds the full multi-view
geometry stack: two-view pose on bearing vectors with robust RANSAC, end-to-end relative-pose
estimation, angular bundle adjustment, sphere-sweep stereo depth, and spherical rectification —
all on a new in-house manifold (SO(3)/SE(3)) Levenberg–Marquardt solver with Schur-complement
sparse BA. It also lands stereo-extrinsic calibration validated against TUM-VI's published rig
to ~0.06°, and a verified, figure-rich learning chapter for it.

### Features

* **calib:** stereo extrinsic calibration on TUM-VI, validated vs published (Tier 1) ([5f8163d](https://github.com/Munna-Manoj/DS-MSP/commit/5f8163d3f1828b11e01a6505480243b3481147c6))
* **core,calib:** Schur-complement sparse BA for calibration ([2a833e9](https://github.com/Munna-Manoj/DS-MSP/commit/2a833e99edb4c211c4db7e89455ccea897bd9bcf))
* **core:** in-house manifold LM solver (fast + robust Lie) ([491e90d](https://github.com/Munna-Manoj/DS-MSP/commit/491e90d5041a8dab73a889ccc9204f80ec568347))
* **lie:** manifold-correct pose optimization (SO(3)/SE(3) on the manifold) ([85dc7b3](https://github.com/Munna-Manoj/DS-MSP/commit/85dc7b35fc2fd02d7a55fdae9562d3473b296025))
* **mvg,stereo:** angular two-view BA + spherical rectification ([28b3306](https://github.com/Munna-Manoj/DS-MSP/commit/28b33065dfd5d4e456083366b849d1f2d164e702))
* **mvg:** estimate_relative_pose — end-to-end robust two-view pose ([23987ef](https://github.com/Munna-Manoj/DS-MSP/commit/23987ef366f4abde47a96f31c6568550abff25ce))
* **mvg:** two-view geometry on bearing vectors ([27aba96](https://github.com/Munna-Manoj/DS-MSP/commit/27aba96a8f02c50ac050f1e7187abf61187b5406))
* **mvg:** robust relative pose (RANSAC + spherical whitening) ([02fb0c5](https://github.com/Munna-Manoj/DS-MSP/commit/02fb0c5741dfa0d4c74d7ee8c21c82c633fca150))
* **ops:** chart reprojection library (sphere/cylinder/pinhole/cubemap/tangent) ([a8ea7ad](https://github.com/Munna-Manoj/DS-MSP/commit/a8ea7adf594d976d5ae91bf51c64b52b3aaae54c))
* **stereo:** sphere-sweep stereo (depth on raw fisheye, no rectification) ([5243693](https://github.com/Munna-Manoj/DS-MSP/commit/5243693ac5cbd70ca45f4e45b96d9f7a3adff427))


### Bug Fixes

* **detect:** multi-scale + board-guided AprilGrid detection for the fisheye periphery ([8ad0369](https://github.com/Munna-Manoj/DS-MSP/commit/8ad03695a62d5f85be18dd4270f529225369c97c))


### Documentation

* add 3D pipeline render (colourful world → fisheye), verified exact ([17f61d8](https://github.com/Munna-Manoj/DS-MSP/commit/17f61d82d7d640875fe7def5ddde4886e0dfde79))
* add the Tier-1 geometry roadmap ([65e5e3c](https://github.com/Munna-Manoj/DS-MSP/commit/65e5e3c9d23440b32f3e2a4b0b189b9370432d89))
* **learn:** Chapter 3 — projection validity & the &gt;180° cone (rescues original assets) ([a635829](https://github.com/Munna-Manoj/DS-MSP/commit/a635829c90bcafecb81607c0856c3bf3d05e2a2f))
* **learn:** clarity pass + visuals (GIFs from TUM-VI data, Mermaid) to standard ([bc27a5f](https://github.com/Munna-Manoj/DS-MSP/commit/bc27a5f512c68fb6eaa5bae78e80df28dac4f647))
* **learn:** stereo extrinsics chapter + invariance figure ([b5ceade](https://github.com/Munna-Manoj/DS-MSP/commit/b5ceadeb1240a24cc79efbf994c369a7faef6113))
* point-by-point Double Sphere pipeline render ([5b53f63](https://github.com/Munna-Manoj/DS-MSP/commit/5b53f639281d841eaeb3380ee312167f9abaad1e))
* prove conversion math with checkerboard corners across all 4 representations ([9ee9659](https://github.com/Munna-Manoj/DS-MSP/commit/9ee9659dde1139c6b64d5add0f46b4b92e82effd))
* **readme:** pip install ds-msp + PyPI badge (v0.3.0 published) ([e3590a5](https://github.com/Munna-Manoj/DS-MSP/commit/e3590a5733ff96af2b13fb9b4e5337bf249ff7cb))
* **readme:** surface fisheye image-formation + sphere/cylinder/pinhole visuals ([b211ac1](https://github.com/Munna-Manoj/DS-MSP/commit/b211ac15207b49e65a5bb4473d61ef392c942eaf))
* redesign DS render as a verified 2D cross-section (clearer + provably exact) ([c0adbcf](https://github.com/Munna-Manoj/DS-MSP/commit/c0adbcf4eb1090b3fb02e83e692ac2f980554c60))
* sphere/cylinder/pinhole reprojection deep-dive + verified pixel maps ([300ce30](https://github.com/Munna-Manoj/DS-MSP/commit/300ce309878ef0e2f489e8761bb41553e7c2fabe))
* surface Tier-1 in curriculum nav + learning-docs audit ([138f0d8](https://github.com/Munna-Manoj/DS-MSP/commit/138f0d8d6f06e3a898f53812bf8fdd4bccf5c300))
* turn AprilGrid detection findings into learning material; refresh calib numbers ([620b066](https://github.com/Munna-Manoj/DS-MSP/commit/620b066a64b41bee787003651f39301f0acfe09f))

## [0.3.0] — 2026-06-20

First public, CI-tested, PyPI-ready release.

### Added
- **Calibration from real images.** `ds_msp.calib.detect_aprilgrid` (AprilGrid detection
  adapter, optional `[calib]` extra) + `AprilGridTarget` (board geometry); a robust loss
  (`loss=` / `f_scale=`) for `ds_msp.calib.calibrate`.
- **Learning curriculum** (`docs/learn/`) with five runnable examples on real TUM-VI data,
  including the calibration capstone (detect → bundle-adjust → match the published reference).
- **Continuous integration** — GitHub Actions running `ruff` + `import-linter` + `mypy` +
  `pytest` on Python 3.10–3.12, plus README badges.
- **Benchmarks** — `benchmarks/benchmark.py`: accuracy vs OpenCV (~1e-13 px) and the
  analytic-vs-finite-difference Jacobian speedup.
- **Dataset guide** (`datasets/README.md`) mapping each roadmap tier to its data.
- **Packaging metadata** — license (MIT), classifiers, project URLs, keywords; this CHANGELOG.

### Changed
- Minimum Python is now **3.10** (the NumPy/SciPy stack requires it).
- README refactored into a structured, guided page.

### Fixed
- `ds_msp.model` now correctly re-exports `ds_project_jacobian` (was referenced by
  `calibrate.py` and the README but missing from the re-export list).
- `import-linter` contract for service-layer independence (`ops`/`adapt`/`calib`).
- §7.2 README math now renders correctly on GitHub.

## [0.2.0]

- Multi-model camera library (UCM, EUCM, Kannala-Brandt, RadTan, OCamCalib) behind one
  `CameraModel` contract, with model conversion and Kalibr YAML I/O.
- `pip install -e .` packaging fix (setuptools flat-layout discovery).
- Double Sphere core with the correct `> 180°` half-space projection validity, analytic
  Jacobians, OpenCV-compatible API, and TI Jacinto LDC export.

[0.3.0]: https://github.com/Munna-Manoj/DS-MSP/releases/tag/v0.3.0
