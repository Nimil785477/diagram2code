# Security

## Report a problem

Please do not write about it in a public issue. Open the
[Security tab](https://github.com/Nimil785477/diagram2code/security), choose **Report a vulnerability** and
describe what happens and how to repeat it. Only the author can read it.

You get a first answer within seven days. Please wait for a fix before you publish anything. You are named
in the release notes if you like.

## Versions

| Version | Security fixes |
| --- | --- |
| `main` and the website | Yes |
| 0.2.0 | Yes |
| 0.1.8 and older on PyPI | No. Please move to 0.2.0 |

## What protects you

- The website has no server that reads pictures. That happens inside your browser. What you agree to share goes to a
  private store that can only be written to, and only from the app
- The installed app answers only to your own computer. Other websites cannot call it or show it inside
  their pages
- Every page allows only its own files. Scripts written into a page do not run
- A shared link and a pasted chart are treated as text from a stranger. Their size is limited, and only
  numbers and names are taken from them
- **Test code** runs code only if it is exactly what diagram2code writes itself. Code with anything else in
  it is read and compared, not run. The command `diagram2code check --code` is different: it runs the file
  you give it, so only use it with files you trust
- Parts by others that the website needs have a fixed version and a fixed hash. A changed file stops the
  build

## Is this copy real?

The website is `https://nimil785477.github.io/diagram2code/`, the source is
`https://github.com/Nimil785477/diagram2code` and the package is `diagram2code` on PyPI. Anything else is not
made by the author.
