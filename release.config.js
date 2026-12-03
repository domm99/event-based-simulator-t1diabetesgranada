var prepareCmd = `
echo VERSION="\${nextRelease.version}" > .env
echo PROJECT_NAME= 'Event-based simulator of DTs and DTAs on T1DiabetesGranada' >> .env
docker build -t davidedomini99/event-based-simulator-t1diabetesgranada:\${nextRelease.version} .
`
var publishCmd = `
docker push davidedomini99/event-based-simulator-t1diabetesgranada:\${nextRelease.version}
git add .env
git commit -m "chore(release): update .env versions to \${nextRelease.version} [skip ci]"
git push
`
var config = require('semantic-release-preconfigured-conventional-commits');
config.plugins.push(
    ["@semantic-release/exec", {
        "prepareCmd": prepareCmd,
        "publishCmd": publishCmd,
    }],
    "@semantic-release/github",
    "@semantic-release/git",
)
module.exports = config
