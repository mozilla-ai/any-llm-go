// Package redirect keeps credentials on the origin the caller sent them to.
//
// net/http removes Authorization and Cookie from a redirect that leaves the
// original domain, and nothing else. Providers that authenticate with another
// header, or through a transport that adds the header on every round trip,
// would hand the key to whichever host the redirect names.
package redirect

import (
	"fmt"
	"net/http"
	"net/url"
	"slices"
	"strings"
)

// maxRedirects matches the limit net/http applies when CheckRedirect is nil.
const maxRedirects = 10

// Credential header names.
const (
	headerAnyLLMKey     = "AnyLLM-Key"
	headerAPIKey        = "Api-Key"
	headerAuthorization = "Authorization"
	headerGoogAPIKey    = "X-Goog-Api-Key"
	headerXAPIKey       = "X-Api-Key"
)

// URL schemes and their default ports.
const (
	portHTTP    = "80"
	portHTTPS   = "443"
	schemeHTTP  = "http"
	schemeHTTPS = "https"
)

// credentialHeaders are the headers that carry an API key for a provider.
var credentialHeaders = []string{
	headerAuthorization,
	headerXAPIKey,
	headerGoogAPIKey,
	headerAPIKey,
	headerAnyLLMKey,
}

// CheckRedirect returns an http.Client.CheckRedirect function that removes
// credential headers from a redirect once any hop in the chain has left the
// origin of the first request, then defers to next. A nil next keeps the
// net/http default of ten redirects.
//
// Once removed, the credentials stay removed: a redirect that leaves the
// origin and then comes back does not get them again.
func CheckRedirect(next func(*http.Request, []*http.Request) error) func(*http.Request, []*http.Request) error {
	return func(req *http.Request, via []*http.Request) error {
		if len(via) > 0 && chainLeftOrigin(append(slices.Clone(via), req)) {
			// net/http builds req for this hop and reads its headers after
			// this call, so this is the supported place to edit them.
			for _, header := range credentialHeaders {
				req.Header.Del(header)
			}
		}

		if next != nil {
			return next(req, via)
		}
		if len(via) >= maxRedirects {
			return fmt.Errorf("stopped after %d redirects", maxRedirects)
		}
		return nil
	}
}

// LeftOrigin reports whether req is a client redirect and any hop of its
// redirect chain, req included, is on a different origin than the request that
// started the chain. A transport that adds a credential on every round trip
// uses it to skip those hops.
//
// When a redirect response does not name the request that got it, the chain
// cannot be checked, and LeftOrigin reports true.
func LeftOrigin(req *http.Request) bool {
	chain, ok := redirectChain(req)
	if !ok {
		return true
	}
	return chainLeftOrigin(chain)
}

// chainLeftOrigin reports whether any request in chain is on a different
// origin than the first one.
func chainLeftOrigin(chain []*http.Request) bool {
	if len(chain) < 2 {
		return false
	}
	first := chain[0].URL
	return slices.ContainsFunc(chain[1:], func(hop *http.Request) bool {
		return !sameOrigin(first, hop.URL)
	})
}

// port returns the port of u, or the default port of its scheme.
func port(u *url.URL) string {
	if p := u.Port(); p != "" {
		return p
	}
	switch u.Scheme {
	case schemeHTTP:
		return portHTTP
	case schemeHTTPS:
		return portHTTPS
	default:
		return ""
	}
}

// redirectChain follows the redirect responses back to the request the caller
// sent, and returns the requests in the order they were sent, ending with req.
// It reports false when a redirect response does not name the request that got it.
func redirectChain(req *http.Request) ([]*http.Request, bool) {
	if req.Response == nil {
		return []*http.Request{req}, true
	}
	if req.Response.Request == nil {
		return nil, false
	}
	chain, ok := redirectChain(req.Response.Request)
	if !ok {
		return nil, false
	}
	return append(chain, req), true
}

// sameOrigin reports whether a credential sent to first may also go to next.
func sameOrigin(first, next *url.URL) bool {
	if !strings.EqualFold(first.Hostname(), next.Hostname()) {
		return false
	}
	if first.Scheme == next.Scheme {
		return port(first) == port(next)
	}
	// An upgrade from plain HTTP to HTTPS on the default ports stays with the same host.
	return first.Scheme == schemeHTTP && next.Scheme == schemeHTTPS && port(first) == portHTTP && port(next) == portHTTPS
}
