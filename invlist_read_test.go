package faiss

import (
	"encoding/binary"
	"fmt"
	"math"
	"os"
	"path/filepath"
	"reflect"
	"runtime"
	"sort"
	"testing"
)

func TestMergeInvlistRangesTouchesJoinEvenIfGapZero(t *testing.T) {
	need := []invlistLoc{
		{listID: 1, offset: 150, bytes: 50},
		{listID: 0, offset: 100, bytes: 50},
	}
	got := mergeInvlistRanges(need, 0)
	if len(got) != 1 {
		t.Fatalf("touching clusters: %d ranges, want 1", len(got))
	}
	if got[0].start != 100 || got[0].length != 100 || len(got[0].lists) != 2 {
		t.Fatalf("range %+v", got[0])
	}
}

func TestMergeInvlistRangesHoleNeedsBudget(t *testing.T) {
	const hole = 100
	need := []invlistLoc{
		{listID: 0, offset: 0, bytes: 50},
		{listID: 2, offset: 50 + hole, bytes: 50},
	}
	split := mergeInvlistRanges(need, hole-1)
	if len(split) != 2 {
		t.Fatalf("hole %d with budget %d: %d ranges, want 2", hole, hole-1, len(split))
	}
	joined := mergeInvlistRanges(need, hole)
	if len(joined) != 1 {
		t.Fatalf("hole %d with budget %d: %d ranges, want 1", hole, hole, len(joined))
	}
	if joined[0].length != 50+hole+50 {
		t.Fatalf("joined length %d want %d", joined[0].length, 50+hole+50)
	}
}

func TestMergeInvlistRangesSkipsEmpty(t *testing.T) {
	need := []invlistLoc{
		{listID: 0, offset: 0, bytes: 0},
		{listID: 1, offset: 0, bytes: 40},
	}
	got := mergeInvlistRanges(need, 1<<20)
	if len(got) != 1 || got[0].lists[0].listID != 1 {
		t.Fatalf("%+v", got)
	}
}

func TestInstallQueryInvlists(t *testing.T) {
	if runtime.GOOS != "linux" || !nativeLittleEndian {
		t.Skip("requires Linux with native little-endian ID views")
	}
	for _, direct := range []string{"0", "1"} {
		t.Run("direct="+direct, func(t *testing.T) {
			t.Setenv("EMBER_INVLIST_ODIRECT", direct)
			base := filepath.Join(t.TempDir(), "db")
			writeQueryShard(t, base, 0, 4, []uint64{2, 3, 0}, []int64{0, 13, 10})
			writeQueryShard(t, base, 1, 4, []uint64{1}, []int64{11})
			clusters, files := []int64{0, 1, 2}, []int64{0, 1, 0}
			search := func(t *testing.T, idx Index) ([]float32, []int64) {
				t.Helper()
				if err := TuneIVFSearch(idx, len(clusters), IVFParallelLists); err != nil {
					t.Fatal(err)
				}
				ds, ids, err := SearchPreassigned(idx, []float32{0, 0, 0, 0}, 2, clusters, []float32{0, 0, 0})
				if err != nil {
					t.Fatal(err)
				}
				return ds, ids
			}
			copied := newQueryTestIndex(t, 4)
			defer copied.Delete()
			old, oldStats, err := ReadInvlistsGap(base, clusters, files, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer ReleaseInvlistPayloads(old)
			if err := InstallInvlists(copied, old); err != nil {
				t.Fatal(err)
			}
			ReleaseInvlistPayloads(old)
			wantD, wantIDs := search(t, copied)
			if !reflect.DeepEqual(wantIDs, []int64{10, 11}) {
				t.Fatalf("unexpected copied result: %v", wantIDs)
			}
			for i := 0; i < 2; i++ {
				func() {
					lists, stats, err := ReadQueryInvlists(base, clusters, files, 0)
					if err != nil {
						t.Fatal(err)
					}
					defer ReleaseInvlistPayloads(lists)
					idx := newQueryTestIndex(t, 4)
					defer idx.Delete()
					if stats != oldStats || stats.ReadAts != 2 || len(lists) != 3 {
						t.Fatalf("wrong read: stats=%+v want=%+v lists=%d", stats, oldStats, len(lists))
					}
					borrowed, err := InstallQueryInvlists(idx, lists)
					if err != nil || !borrowed || idx.Ntotal() != 2 {
						t.Fatalf("attach: borrowed=%v ntotal=%d err=%v", borrowed, idx.Ntotal(), err)
					}
					ds, ids := search(t, idx)
					if !reflect.DeepEqual(ds, wantD) || !reflect.DeepEqual(ids, wantIDs) {
						t.Fatalf("borrowed results (%v %v), want (%v %v)", ds, ids, wantD, wantIDs)
					}
					if i == 0 {
						for _, l := range lists {
							if l.ListID == 0 {
								binary.LittleEndian.PutUint32(l.Codes, math.Float32bits(3))
								l.IDs[0] = 100
							}
						}
						ds, ids := search(t, idx)
						if !reflect.DeepEqual(ds, []float32{4, 9}) || !reflect.DeepEqual(ids, []int64{11, 100}) {
							t.Fatalf("Faiss did not see changes in the original buffers: %v %v", ds, ids)
						}
					}
				}()
			}
		})
	}
}

func TestInstallQueryInvlistsCopiesMisalignedIDs(t *testing.T) {
	if runtime.GOOS != "linux" {
		t.Skip("requires Linux payload mappings")
	}
	for _, direct := range []string{"0", "1"} {
		t.Run("direct="+direct, func(t *testing.T) {
			t.Setenv("EMBER_INVLIST_ODIRECT", direct)
			base := filepath.Join(t.TempDir(), "db")
			writeQueryShard(t, base, 0, 1, []uint64{0}, []int64{10})
			lists, _, err := ReadQueryInvlists(base, []int64{0}, []int64{0}, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer ReleaseInvlistPayloads(lists)
			idx := newQueryTestIndex(t, 1)
			defer idx.Delete()
			borrowed, err := InstallQueryInvlists(idx, lists)
			if borrowed || err != nil || lists[0].mappedIDs {
				t.Fatalf("expected fallback for unaligned IDs: borrowed=%v err=%v", borrowed, err)
			}
			ReleaseInvlistPayloads(lists)
			ds, ids, err := SearchPreassigned(idx, []float32{0}, 1, []int64{0}, []float32{0})
			if err != nil || !reflect.DeepEqual(ds, []float32{1}) || !reflect.DeepEqual(ids, []int64{10}) {
				t.Fatalf("fallback results: %v %v %v", ds, ids, err)
			}
		})
	}
}

func TestInstallQueryInvlistsPartialAttachError(t *testing.T) {
	if runtime.GOOS != "linux" || !nativeLittleEndian {
		t.Skip("requires Linux with native little-endian ID views")
	}
	for _, direct := range []string{"0", "1"} {
		t.Run("direct="+direct, func(t *testing.T) {
			t.Setenv("EMBER_INVLIST_ODIRECT", direct)
			base := filepath.Join(t.TempDir(), "db")
			writeQueryShard(t, base, 0, 4, []uint64{0}, []int64{10})
			writeQueryShard(t, base, 1, 4, []uint64{9}, []int64{11})
			lists, _, err := ReadQueryInvlists(base, []int64{0, 9}, []int64{0, 1}, 0)
			if err != nil {
				t.Fatal(err)
			}
			defer ReleaseInvlistPayloads(lists)
			sort.Slice(lists, func(i, j int) bool { return lists[i].ListID < lists[j].ListID })
			idx := newQueryTestIndex(t, 4)
			defer idx.Delete()
			if _, err := InstallQueryInvlists(idx, lists); err == nil || idx.Ntotal() != 1 {
				t.Fatalf("first group should attach and second should fail: ntotal=%d err=%v", idx.Ntotal(), err)
			}
		})
	}
}

func newQueryTestIndex(t *testing.T, d int) *IndexImpl {
	t.Helper()
	quant, err := NewIndexFlatL2(d)
	if err != nil {
		t.Fatal(err)
	}
	if err := quant.Add(make([]float32, 4*d)); err != nil {
		quant.Delete()
		t.Fatal(err)
	}
	idx, err := NewIndexIVFFlat(quant, d, 4)
	if err != nil {
		quant.Delete()
		t.Fatal(err)
	}
	if err := SetIsTrained(idx, true); err != nil {
		idx.Delete()
		t.Fatal(err)
	}
	return idx
}

func writeQueryShard(t *testing.T, base string, fid, d int, listIDs []uint64, ids []int64) {
	t.Helper()
	body := binary.LittleEndian.AppendUint64(nil, uint64(len(listIDs)))
	body = binary.LittleEndian.AppendUint64(body, uint64(4*d))
	body = binary.LittleEndian.AppendUint64(body, uint64(2*len(listIDs)))
	for i, lid := range listIDs {
		body = binary.LittleEndian.AppendUint64(body, lid)
		var nvec uint64
		if ids[i] != 0 {
			nvec = 1
		}
		body = binary.LittleEndian.AppendUint64(body, nvec)
	}
	for _, id := range ids {
		if id != 0 {
			body = binary.LittleEndian.AppendUint32(body, math.Float32bits(float32(id-9)))
			body = append(body, make([]byte, 4*(d-1))...)
			body = binary.LittleEndian.AppendUint64(body, uint64(id))
		}
	}
	if err := os.WriteFile(fmt.Sprintf("%s_invlists_%d", base, fid), body, 0600); err != nil {
		t.Fatal(err)
	}
}

func TestMergeInvlistRangesCountIsReadAtCount(t *testing.T) {
	need := []invlistLoc{
		{listID: 0, offset: 0, bytes: 50},
		{listID: 1, offset: 50, bytes: 50},
		{listID: 2, offset: 50 + 50 + 3<<20, bytes: 50},
	}
	got := mergeInvlistRanges(need, 2<<20)
	if len(got) != 2 {
		t.Fatalf("want 2 ReadAts after merge, got %d", len(got))
	}
}
