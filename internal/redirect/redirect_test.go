package redirect

import (
	"net/http"
	"net/url"
	"testing"

	"github.com/stretchr/testify/require"
)

func testRequest(t *testing.T, rawURL string, previous *http.Request) *http.Request {
	t.Helper()

	req, err := http.NewRequest(http.MethodPost, rawURL, nil)
	require.NoError(t, err)
	if previous != nil {
		req.Response = &http.Response{Request: previous}
	}
	return req
}

func testRequestWithCredentials(t *testing.T, rawURL string) *http.Request {
	t.Helper()

	req := testRequest(t, rawURL, nil)
	for _, header := range credentialHeaders {
		req.Header.Set(header, "secret")
	}
	req.Header.Set("X-Custom", "kept")
	return req
}

func TestSameOrigin(t *testing.T) {
	t.Parallel()

	tests := []struct {
		first string
		name  string
		next  string
		want  bool
	}{
		{name: "same url", first: "https://api.example.com/v1", next: "https://api.example.com/v2", want: true},
		{name: "host case differs", first: "https://API.example.com", next: "https://api.example.com", want: true},
		{
			name:  "explicit default port",
			first: "https://api.example.com",
			next:  "https://api.example.com:443",
			want:  true,
		},
		{name: "http to https upgrade", first: "http://api.example.com", next: "https://api.example.com", want: true},
		{name: "other host", first: "https://api.example.com", next: "https://other.example.net", want: false},
		{name: "subdomain", first: "https://example.com", next: "https://evil.example.com", want: false},
		{name: "other port", first: "https://api.example.com", next: "https://api.example.com:8443", want: false},
		{
			name:  "https to http downgrade",
			first: "https://api.example.com",
			next:  "http://api.example.com",
			want:  false,
		},
		{
			name:  "upgrade from custom port",
			first: "http://api.example.com:8080",
			next:  "https://api.example.com",
			want:  false,
		},
		{name: "unknown scheme change", first: "ftp://api.example.com", next: "https://api.example.com", want: false},
		{name: "unknown scheme kept", first: "ftp://api.example.com", next: "ftp://api.example.com", want: true},
	}

	for _, tc := range tests {
		t.Run(tc.name, func(t *testing.T) {
			t.Parallel()

			first, err := url.Parse(tc.first)
			require.NoError(t, err)
			next, err := url.Parse(tc.next)
			require.NoError(t, err)

			require.Equal(t, tc.want, sameOrigin(first, next))
		})
	}
}

func TestLeftOrigin(t *testing.T) {
	t.Parallel()

	t.Run("first request", func(t *testing.T) {
		t.Parallel()

		require.False(t, LeftOrigin(testRequest(t, "https://api.example.com/v1", nil)))
	})

	t.Run("redirect within the origin", func(t *testing.T) {
		t.Parallel()

		first := testRequest(t, "https://api.example.com/v1", nil)
		require.False(t, LeftOrigin(testRequest(t, "https://api.example.com/v2", first)))
	})

	t.Run("redirect to another origin", func(t *testing.T) {
		t.Parallel()

		first := testRequest(t, "https://api.example.com/v1", nil)
		require.True(t, LeftOrigin(testRequest(t, "https://other.example.net/v1", first)))
	})

	t.Run("compares against the start of the chain", func(t *testing.T) {
		t.Parallel()

		first := testRequest(t, "https://api.example.com/v1", nil)
		second := testRequest(t, "https://other.example.net/v1", first)
		require.True(t, LeftOrigin(testRequest(t, "https://other.example.net/v2", second)))

		sameSecond := testRequest(t, "https://api.example.com/v2", first)
		require.False(t, LeftOrigin(testRequest(t, "https://api.example.com/v3", sameSecond)))
	})

	t.Run("stays left after coming back to the origin", func(t *testing.T) {
		t.Parallel()

		first := testRequest(t, "https://api.example.com/v1", nil)
		second := testRequest(t, "https://other.example.net/v1", first)
		require.True(t, LeftOrigin(testRequest(t, "https://api.example.com/v2", second)))
	})

	t.Run("response without a request", func(t *testing.T) {
		t.Parallel()

		req := testRequest(t, "https://api.example.com/v1", nil)
		req.Response = &http.Response{}
		require.True(t, LeftOrigin(req))
	})

	t.Run("response without a request earlier in the chain", func(t *testing.T) {
		t.Parallel()

		second := testRequest(t, "https://api.example.com/v2", nil)
		second.Response = &http.Response{}
		require.True(t, LeftOrigin(testRequest(t, "https://api.example.com/v3", second)))
	})
}

func TestCheckRedirect(t *testing.T) {
	t.Parallel()

	t.Run("removes credentials on another origin", func(t *testing.T) {
		t.Parallel()

		via := []*http.Request{testRequest(t, "https://api.example.com/v1", nil)}
		req := testRequestWithCredentials(t, "https://other.example.net/v1")

		require.NoError(t, CheckRedirect(nil)(req, via))
		for _, header := range credentialHeaders {
			require.Empty(t, req.Header.Get(header), header)
		}
		require.Equal(t, "kept", req.Header.Get("X-Custom"))
	})

	t.Run("keeps credentials on the same origin", func(t *testing.T) {
		t.Parallel()

		via := []*http.Request{testRequest(t, "https://api.example.com/v1", nil)}
		req := testRequestWithCredentials(t, "https://api.example.com/v2")

		require.NoError(t, CheckRedirect(nil)(req, via))
		for _, header := range credentialHeaders {
			require.Equal(t, "secret", req.Header.Get(header), header)
		}
	})

	t.Run("removes credentials after a hop to another origin", func(t *testing.T) {
		t.Parallel()

		via := []*http.Request{
			testRequest(t, "https://api.example.com/v1", nil),
			testRequest(t, "https://other.example.net/v1", nil),
		}
		req := testRequestWithCredentials(t, "https://api.example.com/v2")

		require.NoError(t, CheckRedirect(nil)(req, via))
		for _, header := range credentialHeaders {
			require.Empty(t, req.Header.Get(header), header)
		}
	})

	t.Run("keeps credentials without a previous request", func(t *testing.T) {
		t.Parallel()

		req := testRequestWithCredentials(t, "https://api.example.com/v1")

		require.NoError(t, CheckRedirect(nil)(req, nil))
		require.Equal(t, "secret", req.Header.Get("X-Api-Key"))
	})

	t.Run("stops after the default limit", func(t *testing.T) {
		t.Parallel()

		via := make([]*http.Request, maxRedirects)
		for i := range via {
			via[i] = testRequest(t, "https://api.example.com/v1", nil)
		}

		require.Error(t, CheckRedirect(nil)(testRequest(t, "https://api.example.com/v2", nil), via))
		require.NoError(t, CheckRedirect(nil)(testRequest(t, "https://api.example.com/v2", nil), via[:maxRedirects-1]))
	})

	t.Run("defers to the wrapped policy", func(t *testing.T) {
		t.Parallel()

		via := []*http.Request{testRequest(t, "https://api.example.com/v1", nil)}
		req := testRequestWithCredentials(t, "https://other.example.net/v1")
		next := func(*http.Request, []*http.Request) error { return http.ErrUseLastResponse }

		require.ErrorIs(t, CheckRedirect(next)(req, via), http.ErrUseLastResponse)
		require.Empty(t, req.Header.Get("X-Api-Key"))
	})
}
