## [1.11.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.10.0...1.11.0) (2026-12-02)

### Features

* add the dataset preprocessing script ([76f9f06](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/76f9f060b0686130e69ba92f158fdff341de3c54))
* budget-matched local baseline with per-DTA retraining ([4da2c4e](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/4da2c4e243178a93854b84b7a82609af3d5d6ae4))
* log the training work of every retraining event ([3b7dd91](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/3b7dd912924038fd5af96fcaf446bd48ecd5968b))
* make personalization configurable ([168a50a](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/168a50afeb74ea497a80e956ea8b5469a8f37688))
* sticky drift flags and population-aware quorum ([47f4224](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/47f42248fdb86fa007c6a66b94848cf8f8bce74c))

### Bug Fixes

* count only error increases as ADWIN degradation ([f10e990](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/f10e990d626b25681bc334155f90b719f138969e))
* deploy the shared model also to DTAs that did not train ([943cf48](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/943cf48ca78858bceb74adbc9d5da5f7664359d6))
* keep the data of inactive patients in the DTA data set ([2361241](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/2361241f628eb5fe5cd46358180f61f20a33c9c4))
* macro-average metrics only over the classes that occur ([c894e49](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/c894e49293552d3521bebe3916a1c924596b5483))
* never mix results of different runs ([c415236](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/c4152368850add6823d51d5e29e675775c869336))
* pick a random subset of patients for capped hospitals ([b82ef9d](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/b82ef9d16e03a78a4298d56bc92a7312cfee2b88))
* run the experiments of this project with docker compose ([cbef5fe](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/cbef5fea64cd0c7d849ca98081bc9d29fdb2d00b))
* start every federated round from the global model ([d215c60](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/d215c60bbcda789b1b96d761ab8fe91e4e88efe3))
* train on all observable data and never use unobservable labels ([c036ea6](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/c036ea6ccd5c06f0b7c9b5f6d047db2a9e467f90))

### Documentation

* describe dataset preparation, configuration and outputs ([60d579d](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/60d579de9425c5e02717a2776de7513527721f34))

### Tests

* add end-to-end simulation smoke tests ([d7f7c39](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/d7f7c3986d42c8fb9390b754363e83d5ea7a704f))

### General maintenance

* add configuration files for the paper experiments ([42ae1d4](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/42ae1d45cb9b635910e7aac4ff4aadd4941ee61f))
* **release:** update .env versions to 1.10.0 [skip ci] ([bc1690b](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/bc1690b0c5eb211a1d4f10ce233a1c12b153940e))

### Refactoring

* drive experiments from a TOML config ([fada9bd](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/fada9bd1dd416dd233396f41f7d914440eed5781))

## [1.10.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.9.0...1.10.0) (2026-10-28)

### Features

* add personalization ([86e0921](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/86e09212e3320f2c1f2eeb05d42112f61472397c))
* more plotters ([8ae8d00](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/8ae8d00a070aaa83a3a0e64b78c1b466407e1267))

### Bug Fixes

* fix inference_interval_days ([3a3be77](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/3a3be774cbc543f982ef8aa8eafeb5eca4821cd8))
* fix personalization in simulator ([0d02fd7](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/0d02fd7a6efe7f70491160c72cf3cae8c1f45c99))

### General maintenance

* better plots ([11b7bb2](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/11b7bb2977db5c8d424add9d2d196cd5a3393708))
* increase mu ([dfb67a6](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/dfb67a66616e209b0acfa2be9e1aeadd93e4a975))
* **release:** update .env versions to 1.9.0 [skip ci] ([3a3732a](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/3a3732ab2c8fb2dcf85c5790ddec7cede88f941b))
* update retrain after time param ([72cf9db](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/72cf9db6bfb9966705539561098367a28c2128d5))

## [1.9.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.8.0...1.9.0) (2026-06-27)

### Features

* implement only local learning ([686d6f3](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/686d6f38ce1b7c016c15b8395fe7201a090e9a4b))
* implement support for quantity skew across hospitals ([4abdd81](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/4abdd81ed5a9e1dcadd183455d451be508b6b240))

### General maintenance

* **release:** update .env versions to 1.8.0 [skip ci] ([905d395](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/905d39545793668216212a253a9e8273c3f86672))
* update mu ([ff2db5b](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/ff2db5bd742b3306ed91e5dc19681f4966361214))

## [1.8.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.7.0...1.8.0) (2026-06-25)

### Features

* implement fedprox ([9b34bcc](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/9b34bcc70d6212208804a8f15ae027d7cc7e448a))
* implement non-iid skew ([6b30d04](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/6b30d04f7b20de2fe352f52b2032bd40b712b7b5))

### General maintenance

* add license ([c15fd12](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/c15fd1260296bc1752c0ef45bf88a3a27c183fbe))
* **release:** update .env versions to 1.7.0 [skip ci] ([c42dcc9](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/c42dcc9aa77ee931760cdc3d140468480a02789a))

## [1.7.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.6.0...1.7.0) (2026-06-24)

### Features

* implement hierarchical trigghering of retrain based on ADWIN ([5487e9a](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/5487e9a4efcdf7a7d8196b2e6962faaff673f9c6))
* implement schedule training for adaptive policies ([529f384](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/529f384e3944ec82b8ad94457d28feb8711ebf28))

### General maintenance

* **release:** update .env versions to 1.6.0 [skip ci] ([82c7759](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/82c7759691a97bf45ffde60ce1465db0cf6da8b5))

## [1.6.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.5.1...1.6.0) (2026-06-24)

### Features

* add support for adaptive policies ([2257f27](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/2257f2788f462b3de7d488b3e7b2ef276ca39147))

### General maintenance

* **release:** update .env versions to 1.5.1 [skip ci] ([d6352d4](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/d6352d4f4e2a97bde52cae8a182292ae3272ae7f))

## [1.5.1](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.5.0...1.5.1) (2026-06-24)

### Bug Fixes

* fix bugs on devices handling when they do not have enough data ([18f529a](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/18f529a0e2cadf234242d7abe72ee2f46bdb6376))

### General maintenance

* **release:** update .env versions to 1.5.0 [skip ci] ([6135eef](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/6135eefcec7bad5d78768857f41c3b9930efc2cd))

## [1.5.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.4.1...1.5.0) (2026-06-24)

### Features

* add some plotters ([cfc250e](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/cfc250e67425ab799104c585ba053c90e0e32b8f))

### Bug Fixes

* remove return false in function which should return none ([56952c3](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/56952c35906f554e23fc88e4184a8a022620f191))

### General maintenance

* increase number of global round ([c53e0a5](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/c53e0a5900d2fcb00b3042824ba3ad552babcd44))
* **release:** update .env versions to 1.4.1 [skip ci] ([193c177](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/193c177e21822321d5cdd056a36155a69b8ad63b))

## [1.4.1](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.4.0...1.4.1) (2026-06-23)

### Bug Fixes

* fix state_dict handling ([bd6f75c](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/bd6f75cec4e60d825b558b84d95921612038daf0))

### General maintenance

* **release:** update .env versions to 1.4.0 [skip ci] ([338e63b](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/338e63b53f3fd579b3bcb77906b43e00e6e8ff37))

## [1.4.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.3.0...1.4.0) (2026-06-23)

### Features

* implement model sharing from FL server to DTAs to HDTs ([d5902a6](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/d5902a67221951e08c8015eb293f8e3389c9cf17))

### Bug Fixes

* adapt train method for FL execution ([dcb2762](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/dcb27621c8035605f7a4f8e1a5034e8bb35d9c55))
* add check on at least one DT active when training ([012482a](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/012482a907f0ecd50c099ee1cfbe9a91fd5a9727))
* update dts data ([db5fa11](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/db5fa114a6a92c4ad38ab83262f4459bb21477e9))

### General maintenance

* add debug print ([cead144](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/cead1441451fd1f6ec921b97795a8d38ce1d0a5e))
* **release:** update .env versions to 1.3.0 [skip ci] ([b6db32d](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/b6db32d5335a65460ab943b1d6f140f8df822d33))

## [1.3.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.2.0...1.3.0) (2026-06-23)

### Features

* add fl hyperparams ([9dbac8d](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/9dbac8d3b5ccd1ec24ed2161c2a45e95af885523))
* implement FL logic in simulator ([6b27174](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/6b2717434faa348548d70089c86a89a39a4187da))
* implement random split of patients among hospitals ([283a5b7](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/283a5b70c7135332fa15e7404d628b4292d98d83))

### Bug Fixes

* fix imports ([0c712b0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/0c712b076eb0a9c1b3493df39f9fb711fa667e74))

### General maintenance

* **release:** update .env versions to 1.2.0 [skip ci] ([3f2d4c1](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/3f2d4c1b2796a97c758860ed9f4f75dac22b9c79))

### Style improvements

* remove trailing comma ([163f1d7](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/163f1d7fdca72b8d0e6877bc32e8fc9621e9014e))

## [1.2.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.1.0...1.2.0) (2026-06-23)

### Features

* add inference monitor ([4996be0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/4996be05db726f8c63d58539acbcdf0f2e386dca))
* implement FL server with FedAvg ([cc69aeb](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/cc69aeb8ff137004db430387c9cc68bb38dbd964))

### Bug Fixes

* add PeriodicInferenceMonitor import ([d0025ed](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/d0025ed47da164a3a24a985d12846888be5038c0))
* fix imports ([6c1f8ef](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/6c1f8ef3e404865a4ce399c58e85faca9e5c2488))
* fix imports ([4ed6357](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/4ed635772f458cb2e7f00c8e727c203ffa5fee71))
* remove codecarbon import ([6557d3b](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/6557d3b147d901aa68dc37d7b7bfbc0a96aa4b4b))

### General maintenance

* **release:** update .env versions to 1.1.0 [skip ci] ([ee3ea22](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/ee3ea22f7a9c9d28ce24d3067d7168f67ba5f35f))

## [1.1.0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/compare/1.0.0...1.1.0) (2026-06-23)

### Features

* add DTA ([92cd1f8](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/92cd1f8f0add36403c6c702ed5a4952a5a2148d5))
* add HDT ([4c9f14a](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/4c9f14a0ef1d91122ca1959d4d8993a338bc81de))

### Bug Fixes

* fix project name in release config ([e513cf3](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/e513cf3c0992a2f027fd0644a3ad2313e8eebe53))

### General maintenance

* **release:** update .env versions to 1.0.0 [skip ci] ([e26213d](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/e26213dcfc0edfd8a464744f3d930f2afe8a5eff))

## 1.0.0 (2026-06-23)

### Features

* add learning configs ([2419f72](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/2419f723f3fbb9348bc91d213d47e86dd87f7da6))
* add learning utils ([eb925d0](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/eb925d0e7abcddb48e7d92baccf661ae0ad8e0e6))
* add simulator ([4bf22aa](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/4bf22aae1f47198a7e0e1bb56fcf407e0ab5c26a))
* setup main for RetrainAfterTime experiment ([cafedac](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/cafedacec4dc0ee8491df1ea1d27dabab1a3962b))

### Dependency updates

* **deps:** add requirements ([8b6e75b](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/8b6e75b426e2294a9c1ac65eb31689d2d6e73835))

### General maintenance

* fix project name ([415e8c5](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/415e8c50b54adb72963cd2cc896c2e5db1e107fb))
* ignoring dataset ([8e4c5df](https://github.com/domm99/experiments-2026-jbhi-DTAs-for-FL/commit/8e4c5dfeb95bfb5b48180462d4ad836508912e11))
