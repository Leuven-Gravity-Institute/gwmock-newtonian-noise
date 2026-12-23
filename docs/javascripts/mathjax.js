window.MathJax = {
    tex: {
        inlineMath: [['\\(', '\\)']],
        displayMath: [['\\[', '\\]']],
        processEscapes: true,
        processEnvironments: true,
    },
    options: {
        ignoreHtmlClass: '.*|',
        processHtmlClass: 'arithmatex',
    },
}

// Load one exact MathJax release: the browser refuses the script if its bytes do not match the hash.
// The full bundle contains the TeX extensions, which the smaller bundles load as separate, unchecked scripts.
// To update, change the version and the hash together:
//   curl -s <url> | openssl dgst -sha384 -binary | base64 -w0
const mathjaxScript = document.createElement('script')
mathjaxScript.src = 'https://unpkg.com/mathjax@3.2.2/es5/tex-chtml-full.js'
mathjaxScript.integrity =
    'sha384-NR8saakDju74wZ6sprPPhEoWbaP3iVtXVJH12mRSiaIgxMdi33mOQj8bnF2WxzY3'
mathjaxScript.crossOrigin = 'anonymous'
document.head.appendChild(mathjaxScript)

document$.subscribe(() => {
    // Until MathJax has started there is nothing to reset: it typesets the page itself when it starts.
    if (!MathJax.startup?.output) return
    MathJax.startup.output.clearCache()
    MathJax.typesetClear()
    MathJax.texReset()
    MathJax.typesetPromise()
})

component$.subscribe(({ ref }) => {
    if (MathJax.startup?.output && ref.classList.contains('md-annotation')) {
        MathJax.typesetPromise([ref])
    }
})
